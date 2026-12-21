import os
from pypdf import PdfReader
from google import genai
import chromadb
from dotenv import load_dotenv

load_dotenv()

CHROMA_PATH = "data/chroma_db"
COLLECTION_NAME = "legislacao_docs"

def obter_cliente_genai():
    return genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def obter_colecao():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(name=COLLECTION_NAME)

def dividir_texto(texto: str, tamanho: int = 900, sobreposicao: int = 150) -> list[str]:
    chunks = []
    inicio = 0
    while inicio < len(texto):
        fim = inicio + tamanho
        bloco = texto[inicio:fim].strip()
        if bloco:
            chunks.append(bloco)
        inicio += tamanho - sobreposicao
    return chunks

def processar_pdf(caminho_pdf: str, nome_ficheiro: str) -> int:
    reader = PdfReader(caminho_pdf)
    ai_client = obter_cliente_genai()
    colecao = obter_colecao()

    ids, documentos, metadados, embeddings = [], [], [], []
    contador = 0

    for num_pagina, pagina in enumerate(reader.pages, start=1):
        texto = pagina.extract_text() or ""
        if not texto.strip():
            continue

        for bloco in dividir_texto(texto):
            resposta_emb = ai_client.models.embed_content(
                model="gemini-embedding-001",
                contents=bloco,
            )
            vetor = resposta_emb.embeddings[0].values

            ids.append(f"{nome_ficheiro}_p{num_pagina}_c{contador}")
            documentos.append(bloco)
            metadados.append({"fonte": nome_ficheiro, "pagina": num_pagina})
            embeddings.append(vetor)
            contador += 1

    if ids:
        colecao.upsert(
            ids=ids,
            documents=documentos,
            metadatas=metadados,
            embeddings=embeddings,
        )

    return contador