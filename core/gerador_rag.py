from google.genai import types
from core.ingestao import obter_cliente_genai
from core.busca_vetorial import buscar_trechos_relevantes
import time

INSTRUCAO_SISTEMA = (
    "És um assistente jurídico e documental rigoroso. "
    "Responde em português APENAS com base nos trechos de contexto fornecidos. "
    "Cita sempre o nome do documento e o número da página entre parênteses, "
    "por exemplo: (Lei_Trabalho.pdf, pág. 14). "
    "Se a resposta não estiver nos trechos fornecidos, diz explicitamente que "
    "não encontraste essa informação nos documentos carregados. "
    "Não inventes artigos, prazos ou valores."
)


def reescrever_pergunta(ai_client, pergunta: str, historico: list[dict]) -> str:
    """
    Reescreve perguntas de seguimento usando o histórico recente do chat
    para que a busca híbrida encontre o contexto correto.
    """
    if not historico:
        return pergunta

    # Usa apenas as últimas 4 mensagens para não poluir o prompt
    recentes = historico[-4:]
    texto_historico = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in recentes
    )

    prompt = (
        "Com base no histórico da conversa abaixo, reescreve a última pergunta do utilizador "
        "de forma a torná-la totalmente autónoma e clara para uma pesquisa em base de dados de legislação. "
        "Mantém o idioma (português) e os termos jurídicos. Não respondas à pergunta; devolve apenas a pergunta reescrita.\n\n"
        f"Histórico:\n{texto_historico}\n\n"
        f"Última pergunta: {pergunta}\n\n"
        "Pergunta reescrita:"
    )

    try:
        resposta = ai_client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )
        reescrita = (resposta.text or "").strip()
        return reescrita if reescrita else pergunta
    except Exception:
        return pergunta


def responder_pergunta(pergunta: str, historico: list[dict] = None) -> dict:
    # 1. Criar o cliente usando a função auxiliar já importada
    ai_client = obter_cliente_genai()

    # 2. Reescrever a pergunta (se houver histórico) e fazer a busca híbrida
    pergunta_busca = reescrever_pergunta(ai_client, pergunta, historico or [])
    trechos = buscar_trechos_relevantes(pergunta_busca, top_k=5)

    if not trechos:
        return {
            "resposta": "Não existem documentos carregados na base de dados. Carregue primeiro um PDF na página de Documentos.",
            "fontes": [],
        }

    blocos_contexto = []
    for i, t in enumerate(trechos, start=1):
        blocos_contexto.append(
            f"[Trecho {i} | Ficheiro: {t['fonte']} | Página: {t['pagina']}]\n{t['texto']}"
        )

    contexto_unificado = "\n\n---\n\n".join(blocos_contexto)

    prompt = (
        f"Contexto recuperado dos documentos:\n\n"
        f"{contexto_unificado}\n\n"
        f"Pergunta do utilizador: {pergunta}\n\n"
        f"Responde de forma clara, objetiva e fundamentada."
    )

    config = types.GenerateContentConfig(
        system_instruction=INSTRUCAO_SISTEMA,
        temperature=0.2,
    )

    # 3. Gerar resposta com retry automático contra erro 503
    for tentativa in range(3):
        try:
            resposta = ai_client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config=config,
            )
            break
        except Exception as e:
            if ("503" in str(e) or "UNAVAILABLE" in str(e)) and tentativa < 2:
                time.sleep(3)
            else:
                raise e

    return {
        "resposta": resposta.text,
        "fontes": trechos,
    }