import streamlit as st
from core.gerador_rag import responder_pergunta

st.set_page_config(
    page_title="Assistente RAG — Documentos e Legislação",
    page_icon="⚖️",
    layout="wide",
)

st.title("⚖️ Assistente RAG — Documentos e Legislação")
st.caption("Faça perguntas sobre os PDFs carregados na página **Documentos** e receba respostas com citação da fonte e página.")

# Barra lateral com configurações rápidas
with st.sidebar:
    st.header("Configurações de Busca")
    top_k = st.slider(
        "Número de trechos consultados (Top-K)",
        min_value=2,
        max_value=10,
        value=5,
        help="Define quantos parágrafos mais relevantes o ChromaDB envia para o Gemini.",
    )
    if st.button("Limpar histórico do chat"):
        st.session_state.mensagens = []
        st.rerun()

# Inicializar histórico de conversa
if "mensagens" not in st.session_state:
    st.session_state.mensagens = []

# Mostrar mensagens anteriores
for msg in st.session_state.mensagens:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("fontes"):
            with st.expander("Ver trechos originais consultados"):
                for i, fonte in enumerate(msg["fontes"], start=1):
                    st.markdown(
                        f"**Trecho {i}** — `{fonte['fonte']}` (pág. {fonte['pagina']}) "
                        f"| *Distância:* `{fonte['distancia']}`"
                    )
                    st.caption(fonte["texto"])
                    if i < len(msg["fontes"]):
                        st.divider()

# Campo de nova pergunta
if pergunta := st.chat_input("Ex.: Quantos dias de férias tenho direito por ano?"):
    st.session_state.mensagens.append({"role": "user", "content": pergunta})
    with st.chat_message("user"):
        st.markdown(pergunta)

    with st.chat_message("assistant"):
        with st.spinner("A pesquisar nos documentos e a redigir a resposta..."):
            try:
                resultado = responder_pergunta(pergunta, historico=st.session_state.mensagens[:-1])
                resposta_texto = resultado["resposta"]
                fontes = resultado["fontes"]

                st.markdown(resposta_texto)

                if fontes:
                    with st.expander("Ver trechos originais consultados"):
                        for i, fonte in enumerate(fontes, start=1):
                            st.markdown(
                                f"**Trecho {i}** — `{fonte['fonte']}` (pág. {fonte['pagina']}) "
                                f"| *Distância:* `{fonte['distancia']}`"
                            )
                            st.caption(fonte["texto"])
                            if i < len(fontes):
                                st.divider()

                st.session_state.mensagens.append({
                    "role": "assistant",
                    "content": resposta_texto,
                    "fontes": fontes,
                })
            except Exception as e:
                st.error(f"Ocorreu um erro ao gerar a resposta: {e}")