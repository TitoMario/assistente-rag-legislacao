import os
import streamlit as st
from core.ingestao import processar_pdf, obter_conexao

PASTA_DOCS = "data/documentos"
os.makedirs(PASTA_DOCS, exist_ok=True)

st.set_page_config(page_title="Documentos | Assistente RAG", page_icon="📚", layout="wide")

st.title("📚 Gestão de Documentos")
st.write("Carregue ficheiros PDF (leis, regulamentos, apostilas) para indexar na base de conhecimento vetorial (Supabase).")

# Seletor das 2 opções de leitura
modo_leitura = st.radio(
    "Modo de leitura do PDF:",
    options=[
        "PDF com texto selecionável (Rápido — pypdf)",
        "PDF digitalizado / Automático (OCR via Gemini se necessário)",
    ],
    index=0,
    help=(
        "Escolha a primeira opção para PDFs exportados do Word/sistema. "
        "Escolha a segunda opção para Diários da República ou decretos digitalizados (imagem)."
    ),
)
usar_ocr = modo_leitura.startswith("PDF digitalizado")

# Upload de novos PDFs
ficheiros_enviados = st.file_uploader(
    "Selecione um ou mais ficheiros PDF",
    type=["pdf"],
    accept_multiple_files=True,
)

if ficheiros_enviados:
    if st.button("Processar e Indexar PDFs", type="primary"):
        for ficheiro in ficheiros_enviados:
            caminho_destino = os.path.join(PASTA_DOCS, ficheiro.name)
            with open(caminho_destino, "wb") as f:
                f.write(ficheiro.getbuffer())

            mensagem_spinner = (
                f"A extrair texto de '{ficheiro.name}' (com OCR automático ativado)..."
                if usar_ocr
                else f"A extrair texto de '{ficheiro.name}'..."
            )
            with st.spinner(mensagem_spinner):
                try:
                    resultado = processar_pdf(
                        caminho_destino,
                        ficheiro.name,
                        usar_ocr=usar_ocr,
                    )

                    if resultado["blocos"] == 0:
                        st.warning(f"'{ficheiro.name}': {resultado['aviso']}")
                    else:
                        if resultado["aviso"]:
                            st.info(resultado["aviso"])
                        st.success(
                            f"'{ficheiro.name}' indexado com sucesso "
                            f"({resultado['blocos']} trechos guardados via {resultado['metodo'].upper()})."
                        )
                except Exception as e:
                    st.error(f"Erro ao processar '{ficheiro.name}': {e}")

st.divider()
st.subheader("Documentos indexados na base vetorial")

try:
    with obter_conexao() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT fonte, COUNT(*) AS qtd_blocos
                FROM legislacao_docs
                GROUP BY fonte
                ORDER BY fonte;
                """
            )
            documentos = cursor.fetchall()

    if not documentos:
        st.info("Ainda não existem documentos indexados. Carregue um PDF acima para começar.")
    else:
        for nome_ficheiro, qtd_blocos in documentos:
            col1, col2, col3 = st.columns([4, 2, 1])
            col1.write(f"**{nome_ficheiro}**")
            col2.write(f"{qtd_blocos} trechos indexados")
            if col3.button("Remover", key=f"del_{nome_ficheiro}"):
                with obter_conexao() as conn:
                    with conn.cursor() as cursor:
                        cursor.execute(
                            "DELETE FROM legislacao_docs WHERE fonte = %s;",
                            (nome_ficheiro,),
                        )
                    conn.commit()

                caminho_local = os.path.join(PASTA_DOCS, nome_ficheiro)
                if os.path.exists(caminho_local):
                    os.remove(caminho_local)
                st.rerun()
except Exception as e:
    st.error(f"Não foi possível ler a base vetorial: {e}")
