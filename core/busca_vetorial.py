import re
from rank_bm25 import BM25Okapi
from core.ingestao import (
    MODELO_EMBEDDING,
    formatar_vetor_pg,
    obter_cliente_genai,
    obter_conexao,
)


def tokenizar(texto: str) -> list[str]:
    """Divide o texto em tokens simples em minúsculas para o BM25."""
    return re.findall(r"\w+", texto.lower())


def buscar_trechos_relevantes(pergunta: str, top_k: int = 5) -> list[dict]:
    """
    Realiza busca híbrida (Vetorial no Supabase pgvector + BM25)
    combinada com Reciprocal Rank Fusion (RRF).
    """
    with obter_conexao() as conn:
        with conn.cursor() as cursor:
            cursor.execute("SELECT COUNT(*) FROM legislacao_docs;")
            total_docs = cursor.fetchone()[0]
            if total_docs == 0:
                return []

            ai_client = obter_cliente_genai()

            # 1. Busca Vetorial (Semântica) via pgvector (distância de cosseno <=>)
            emb_resposta = ai_client.models.embed_content(
                model=MODELO_EMBEDDING,
                contents=pergunta,
            )
            vetor_pergunta_str = formatar_vetor_pg(emb_resposta.embeddings[0].values)

            k_busca = min(top_k * 2, total_docs)
            cursor.execute(
                """
                SELECT id, fonte, pagina, conteudo, (embedding <=> %s::vector) AS distancia
                FROM legislacao_docs
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (vetor_pergunta_str, vetor_pergunta_str, k_busca),
            )
            linhas_vetoriais = cursor.fetchall()

            ids_vetoriais = []
            docs_map = {}
            metas_map = {}
            dist_map = {}

            for doc_id, fonte, pagina, conteudo, dist in linhas_vetoriais:
                ids_vetoriais.append(doc_id)
                docs_map[doc_id] = conteudo
                metas_map[doc_id] = {"fonte": fonte, "pagina": pagina}
                dist_map[doc_id] = round(float(dist), 4)

            # 2. Busca por Palavra-Chave (BM25) sobre os documentos da tabela
            cursor.execute("SELECT id, fonte, pagina, conteudo FROM legislacao_docs;")
            todos = cursor.fetchall()

    todos_ids = [r[0] for r in todos]
    todos_docs = [r[3] for r in todos]
    todos_metas = [{"fonte": r[1], "pagina": r[2]} for r in todos]

    corpus_tokenizado = [tokenizar(d) for d in todos_docs]
    bm25 = BM25Okapi(corpus_tokenizado)
    scores_bm25 = bm25.get_scores(tokenizar(pergunta))

    indices_bm25 = sorted(
        range(len(scores_bm25)), key=lambda i: scores_bm25[i], reverse=True
    )[:k_busca]

    ids_bm25 = []
    for idx in indices_bm25:
        if scores_bm25[idx] > 0:
            doc_id = todos_ids[idx]
            ids_bm25.append(doc_id)
            docs_map[doc_id] = todos_docs[idx]
            metas_map[doc_id] = todos_metas[idx]

    # 3. Combinar rankings com Reciprocal Rank Fusion (RRF)
    rrf_scores = {}
    k_rrf = 60

    for rank, doc_id in enumerate(ids_vetoriais):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k_rrf + rank + 1)

    for rank, doc_id in enumerate(ids_bm25):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k_rrf + rank + 1)

    melhores_ids = sorted(
        rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True
    )[:top_k]

    resultados = []
    for doc_id in melhores_ids:
        resultados.append(
            {
                "texto": docs_map[doc_id],
                "fonte": metas_map[doc_id].get("fonte", "Desconhecido"),
                "pagina": metas_map[doc_id].get("pagina", "?"),
                "distancia": dist_map.get(doc_id, round(1 - rrf_scores[doc_id], 4)),
            }
        )

    return resultados
