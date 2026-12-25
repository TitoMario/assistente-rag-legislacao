import os
import time
from pypdf import PdfReader
from google import genai
from google.genai import types
import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv

load_dotenv(override=True)

MODELO_EMBEDDING = "gemini-embedding-001"
MODELO_OCR = "gemini-3.5-flash-lite"


def _obter_segredo(nome: str) -> str | None:
    """Lê a variável do .env/ambiente ou dos Segredos do Streamlit Cloud."""
    valor = os.getenv(nome)
    if valor:
        return valor
    try:
        import streamlit as st
        return st.secrets.get(nome)
    except Exception:
        return None


def obter_cliente_genai():
    api_key = _obter_segredo("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY não encontrada no .env nem nos Segredos do Streamlit Cloud.")
    return genai.Client(api_key=api_key)


def obter_conexao():
    database_url = _obter_segredo("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL não encontrada no .env nem nos Segredos do Streamlit Cloud.")
    return psycopg2.connect(database_url)


def formatar_vetor_pg(vetor: list[float]) -> str:
    """Converte a lista de floats para o formato string aceite pelo pgvector."""
    return "[" + ",".join(f"{x:.6f}" for x in vetor) + "]"


def dividir_texto(texto: str, tamanho: int = 2500, sobreposicao: int = 300) -> list[str]:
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
        "Faz a leitura OCR (reconhecimento ótico de caracteres) deste documento PDF oficial em português. "
        "Extrai o texto de cada página mantendo os artigos e parágrafos legíveis. "
        "Inicia cada página com o marcador exatamente neste formato: ---PAGINA X--- (onde X é o número da página, começando em 1)."
    )

    resposta = None
    for tentativa in range(3):
        try:
            resposta = ai_client.models.generate_content(
                model=MODELO_OCR,
                contents=[
                    types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
                    prompt_ocr,
                ],
                config=types.GenerateContentConfig(temperature=0.0),
            )
            break
        except Exception as e:
            if ("503" in str(e) or "429" in str(e)) and tentativa < 2:
                time.sleep(10)
            else:
                raise RuntimeError(f"Falha na chamada de OCR do Gemini: {e}") from e

    texto_completo = (getattr(resposta, "text", None) or "").strip()

    if not texto_completo:
        # Mostra o motivo exato se o Gemini devolver vazio (ex.: RECITATION, MAX_TOKENS, SAFETY)
        motivo = "resposta vazia"
        if getattr(resposta, "candidates", None):
            motivo = f"finish_reason={resposta.candidates[0].finish_reason}"
        raise RuntimeError(f"O Gemini devolveu OCR vazio ({motivo}).")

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


def gerar_embeddings_em_lote(ai_client, textos: list[str], tamanho_lote: int = 20) -> list[list[float]]:
    """
    Gera embeddings em lotes pequenos para respeitar o limite de 30.000 tokens/minuto
    do plano gratuito do Gemini.
    """
    todos_vetores = []

    for i in range(0, len(textos), tamanho_lote):
        lote = textos[i : i + tamanho_lote]

        for tentativa in range(5):
            try:
                resposta = ai_client.models.embed_content(
                    model=MODELO_EMBEDDING,
                    contents=lote,
                )
                for emb in resposta.embeddings:
                    todos_vetores.append(emb.values)
                break
            except Exception as e:
                erro_str = str(e)
                if "PerDay" in erro_str or "per day" in erro_str.lower():
                    raise RuntimeError(
                        "Limite diário gratuito da API de embeddings do Gemini atingido (1.000 pedidos/dia). "
                        "Aguarde a renovação da cota ou utilize uma nova GEMINI_API_KEY."
                    ) from e
                if "429" in erro_str or "RESOURCE_EXHAUSTED" in erro_str:
                    if tentativa < 4:
                        time.sleep(65)  # aguarda renovação da janela de 1 minuto
                    else:
                        raise e
                else:
                    raise e

        # Pausa entre lotes para não estourar os 30.000 tokens/minuto
        if i + tamanho_lote < len(textos):
            time.sleep(25)

    return todos_vetores

def processar_pdf(caminho_pdf: str, nome_ficheiro: str, usar_ocr: bool = True) -> dict:
    """
    Processa um PDF e guarda os vetores no Supabase (pgvector) usando embeddings em lote.
    """
    reader = PdfReader(caminho_pdf)
    ai_client = obter_cliente_genai()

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
    registos = []
    documentos = []
    contador = 0

    for num_pagina, texto in paginas_extraidas:
        for bloco in dividir_texto(texto):
            doc_id = f"{nome_ficheiro}_p{num_pagina}_c{contador}"
            documentos.append(bloco)
            registos.append((doc_id, nome_ficheiro, num_pagina, bloco))
            contador += 1

    # 4. Gerar embeddings em lotes e gravar no Supabase (pgvector)
    if registos:
        embeddings = gerar_embeddings_em_lote(ai_client, documentos, tamanho_lote=20)
        linhas_sql = [
            (r[0], r[1], r[2], r[3], formatar_vetor_pg(emb))
            for r, emb in zip(registos, embeddings)
        ]

        with obter_conexao() as conn:
            with conn.cursor() as cursor:
                execute_values(
                    cursor,
                    """
                    INSERT INTO legislacao_docs (id, fonte, pagina, conteudo, embedding)
                    VALUES %s
                    ON CONFLICT (id) DO UPDATE SET
                        fonte = EXCLUDED.fonte,
                        pagina = EXCLUDED.pagina,
                        conteudo = EXCLUDED.conteudo,
                        embedding = EXCLUDED.embedding
                    """,
                    linhas_sql,
                    template="(%s, %s, %s, %s, %s::vector)",
                    page_size=50,
                )
            conn.commit()

    return {
        "blocos": contador,
        "metodo": metodo,
        "aviso": aviso,
    }
