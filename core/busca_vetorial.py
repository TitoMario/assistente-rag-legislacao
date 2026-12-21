from core.ingestao import obter_cliente_genai, obter_colecao

def buscar_trechos_relevantes(pergunta: str, top_k: int = 5) -> list[dict]:
    ai_client = obter_cliente_genai()
    colecao = obter_colecao()

    resposta_emb = ai_client.models.embed_content(
        model="gemini-embedding-001",
        contents=pergunta,
    )
    vetor_pergunta = resposta_emb.embeddings[0].values

    resultados = colecao.query(
        query_embeddings=[vetor_pergunta],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    trechos = []
    docs = resultados.get("documents", [[]])[0]
    metas = resultados.get("metadatas", [[]])[0]
    dists = resultados.get("distances", [[]])[0]

    for doc, meta, dist in zip(docs, metas, dists):
        trechos.append({
            "texto": doc,
            "fonte": meta.get("fonte", "Desconhecido"),
            "pagina": meta.get("pagina", "?"),
            "distancia": round(float(dist), 4),
        })

    return trechos