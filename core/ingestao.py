import os
import time
from pypdf import PdfReader
from google import genai
from google.genai import types
import chromadb
from dotenv import load_dotenv

load_dotenv()

CHROMA_PATH = "data/chroma_db"
COLLECTION_NAME = "legislacao_docs"
MODELO_EMBEDDING = "gemini-embedding-001"
MODELO_OCR = "gemini-3.5-flash-lite"


def obter_cliente_genai():
    return genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def obter_colecao():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(name=COLLECTION_NAME)


def dividir_texto(texto: str, tamanho: int = 1000, sobreposicao: int = 150) -> list[str]:
    chunks = []
    inicio = 0
    while inicio < len(texto):
        fim = inicio + tamanho
        bloco = texto[inicio:fim].strip()
        if bloco:
            chunks.append(bloco)
        inicio += tamanho - sobreposicao
    return chunks


def extrair_texto_com_ocr_gemini(caminho_pdf: str, ai_client) -> list[tuple[int, str]]:
    """Envia o PDF digitalizado para o Gemini e devolve o texto transcrito por página."""
    with open(caminho_pdf, "rb") as f:
        pdf_bytes = f.read()

    prompt_ocr = (
        "Transcreve fielmente todo o texto visível deste documento PDF em português. "
        "Separa cada página exatamente com o marcador '---PAGINA X---' (onde X é o número da página, começando em 1). "
        "Não resumas, não comentes e não omitas artigos ou parágrafos."
    )

    resposta = ai_client.models.generate_content(
        model=MODELO_OCR,
        contents=[
            types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
            prompt_ocr,
        ],
    )

    texto_completo = resposta.text or ""
    if not texto_completo.strip():
        return []

    paginas = []
    blocos_pagina = texto_completo.split("---PAGINA ")
    for parte in blocos_pagina:
        parte = parte.strip()
        if not parte:
            continue
        if "---" in parte:
            cabecalho, conteudo = parte.split("---", 1)
            try:
                num_pag = int(cabecalho.strip())
            except ValueError:
                num_pag = len(paginas) + 1
            if conteudo.strip():
                paginas.append((num_pag, conteudo.strip()))
        else:
            paginas.append((len(paginas) + 1, parte))

    return paginas


def gerar_embeddings_em_lote(ai_client, textos: list[str], tamanho_lote: int = 50) -> list[list[float]]:
    """Gera embeddings em lotes para evitar erro 429 (limite de 100 pedidos/minuto)."""
    todos_vetores = []

    for i in range(0, len(textos), tamanho_lote):
        lote = textos[i : i + tamanho_lote]

        for tentativa in range(3):
            try:
                resposta = ai_client.models.embed_content(
                    model=MODELO_EMBEDDING,
                    contents=lote,
                )
                for emb in resposta.embeddings:
                    todos_vetores.append(emb.values)
                break
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    if tentativa < 2:
                        time.sleep(40)  # aguarda a renovação da janela de 1 minuto
                    else:
                        raise e
                else:
                    raise e

        # Pequena pausa entre lotes
        if i + tamanho_lote < len(textos):
            time.sleep(1)

    return todos_vetores


def processar_pdf(caminho_pdf: str, nome_ficheiro: str, usar_ocr: bool = True) -> dict:
    """
    Processa um PDF e guarda os vetores no ChromaDB usando embeddings em lote.
    """
    reader = PdfReader(caminho_pdf)
    ai_client = obter_cliente_genai()
    colecao = obter_colecao()

    # 1. Tentar extração normal com pypdf
    paginas_extraidas = []
    for num_pagina, pagina in enumerate(reader.pages, start=1):
        texto = (pagina.extract_text() or "").strip()
        if texto:
            paginas_extraidas.append((num_pagina, texto))

    metodo = "texto"
    aviso = None

    # 2. Se não houver texto selecionável, tentar OCR via Gemini
    if not paginas_extraidas:
        if usar_ocr:
            paginas_extraidas = extrair_texto_com_ocr_gemini(caminho_pdf, ai_client)
            if paginas_extraidas:
                metodo = "ocr"
                aviso = (
                    "O PDF não tinha texto selecionável (parece ser digitalizado). "
                    "O texto foi extraído automaticamente via OCR com o Gemini."
                )
            else:
                return {
                    "blocos": 0,
                    "metodo": "vazio",
                    "aviso": "Não foi possível extrair texto deste PDF, mesmo após tentativa de OCR.",
                }
        else:
            return {
                "blocos": 0,
                "metodo": "vazio",
                "aviso": "Este PDF não contém texto selecionável (é provavelmente uma imagem digitalizada). Ative a opção de OCR para o processar.",
            }

    # 3. Preparar todos os chunks e metadados
    ids, documentos, metadados = [], [], []
    contador = 0

    for num_pagina, texto in paginas_extraidas:
        for bloco in dividir_texto(texto):
            ids.append(f"{nome_ficheiro}_p{num_pagina}_c{contador}")
            documentos.append(bloco)
            metadados.append({"fonte": nome_ficheiro, "pagina": num_pagina})
            contador += 1

    # 4. Gerar embeddings em lotes e gravar no ChromaDB
    if ids:
        embeddings = gerar_embeddings_em_lote(ai_client, documentos, tamanho_lote=50)
        colecao.upsert(
            ids=ids,
            documents=documentos,
            metadatas=metadados,
            embeddings=embeddings,
        )

    return {
        "blocos": contador,
        "metodo": metodo,
        "aviso": aviso,
    }