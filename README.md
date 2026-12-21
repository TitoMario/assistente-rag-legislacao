# Assistente RAG — Análise Inteligente de Documentos e Legislação

Aplicação web modular desenvolvida em **Python** e **Streamlit** que implementa uma arquitetura **RAG (Retrieval-Augmented Generation)** para consulta de legislação, decretos e documentos técnicos em PDF.

O sistema combina extração de texto normal e OCR multimodal, base de dados vetorial local (**ChromaDB**) e modelos **Google Gemini** para gerar respostas fundamentadas com **citação exata do documento e página** e proteção contra alucinações.

## Funcionalidades Principais

- **Processamento em Duplo Modo:**
  - **Extração Normal (`pypdf`):** leitura rápida para PDFs com texto selecionável.
  - **Automático / OCR (`Gemini`):** deteção automática de PDFs digitalizados (imagem) com transcrição via `gemini-3.5-flash-lite`.
- **Ingestão em Lote (Batching):** envio de *chunks* em lotes de 50 para geração de embeddings (`gemini-embedding-001`), evitando erros de limite de quota (`429`).
- **Resiliência Automática:** mecanismo de *retry* para picos temporários de procura da API (`429` e `503`).
- **Interface Web Multipágina:** chat interativo com exibição dos trechos consultados e painel dedicado para upload, listagem e remoção de documentos.
- **Citações e Anti-alucinação:** instruções de sistema rigorosas que obrigam o modelo a responder exclusivamente com base nos trechos recuperados.

## Stack Tecnológica

- **Python 3.12+**
- **Streamlit** — Interface web multipágina
- **Google GenAI SDK** — `gemini-3.5-flash-lite` (geração/OCR) e `gemini-embedding-001` (vetores)
- **ChromaDB** — Base vetorial local persistente
- **pypdf** — Extração de texto página a página

## Estrutura do Projeto

```text
assistente-rag-legislacao/
├── app.py                   # Interface principal Streamlit (chat + fontes citadas)
├── core/
│   ├── __init__.py
│   ├── ingestao.py          # Extração (pypdf / OCR Gemini), chunking e embeddings em lote
│   ├── busca_vetorial.py    # Consulta semântica no ChromaDB (Top-K)
│   └── gerador_rag.py       # Geração de resposta via Gemini com retry e citações
├── pages/
│   └── 1_Documentos.py      # Upload com seletor de modo, listagem e remoção de PDFs
├── data/
│   └── documentos/          # Pasta local para PDFs (ignorada pelo Git)
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md