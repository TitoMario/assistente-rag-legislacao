import os
import re
from google import genai
import chromadb
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv

load_dotenv()

CHROMA_PATH = "data/chroma_db"
COLLECTION_NAME = "legislacao_docs"
MODELO_EMBEDDING = "gemini-embedding-001"


def obter_cliente_genai():
    return genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def obter_colecao():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(name=COLLECTION_NAME)


def tokenizar(texto: str) -> list[str]:
    """Divide o texto em tokens simples em minúsculas para o BM25."""
    return re.findall(r"\w+", texto.lower())


def buscar_trechos_relevantes(pergunta: str, top_k: int = 5) -> list[dict]:
    """
    Realiza busca híbrida (Vetorial + BM25) combinada com Reciprocal Rank Fusion (RRF).
    """
    colecao = obter_colecao()
    total_docs = colecao.count()
    if total_docs == 0:
        return []

    ai_client = obter_cliente_genai()

    # 1. Busca Vetorial (Semântica)
    emb_resposta = ai_client.models.embed_content(
        model=MODELO_EMBEDDING,
        contents=pergunta,
    )
    vetor_pergunta = emb_resposta.embeddings[0].values

    k_busca = min(top_k * 2, total_docs)
    res_vetorial = colecao.query(
        query_embeddings=[vetor_pergunta],
        n_results=k_busca,
        include=["documents", "metadatas", "distances"],
    )

    ids_vetoriais = res_vetorial["ids"][0]
    docs_map = {}
    metas_map = {}
    dist_map = {}

    for doc_id, doc, meta, dist in zip(
        ids_vetoriais,
        res_vetorial["documents"][0],
        res_vetorial["metadatas"][0],
        res_vetorial["distances"][0],
    ):
        docs_map[doc_id] = doc
        metas_map[doc_id] = meta
        dist_map[doc_id] = round(dist, 4)

    # 2. Busca por Palavra-Chave (BM25) sobre os documentos da coleção
    todos = colecao.get(include=["documents", "metadatas"])
    todos_ids = todos["ids"]
    todos_docs = todos["documents"]
    todos_metas = todos["metadatas"]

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

    melhores_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_k]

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