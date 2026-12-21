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

def responder_pergunta(pergunta: str, top_k: int = 5) -> dict:
    trechos = buscar_trechos_relevantes(pergunta, top_k=top_k)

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

    ai_client = obter_cliente_genai()
    resposta = ai_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=INSTRUCAO_SISTEMA,
            temperature=0.2,
        ),
    )

    return {
        "resposta": resposta.text,
        "fontes": trechos,
    }
    
    # ... dentro da sua função de geração da resposta:
    for tentativa in range(3):
        try:
            resposta = client.models.generate_content(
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