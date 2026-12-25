# Assistente RAG de Legislação Angolana

Assistente jurídico e documental inteligente construído com **Python**, **Streamlit**, **Google Gemini API** e **Supabase (PostgreSQL + pgvector)**. Permite carregar ficheiros PDF (leis, regulamentos, decretos e Diários da República), indexá-los numa base de dados vetorial persistente e fazer perguntas em linguagem natural com respostas fundamentadas e citação exata da fonte e página.

---

## Funcionalidades Principais

- **Ingestão Inteligente de PDFs:**
  - Extração rápida de texto selecionável com `pypdf`.
  - **OCR Automático via Gemini (`gemini-3.5-flash-lite`)** para PDFs digitalizados/imagem.
  - Divisão em trechos (*chunks*) com sobreposição e geração de *embeddings* em lote (`gemini-embedding-001`, 3072 dimensões).
- **Busca Híbrida Avançada (RAG):**
  - Combinação de **busca vetorial (semântica)** no Supabase (`pgvector` com distância de cosseno) e **busca por palavra-chave (BM25)**.
  - Fusão de resultados com **Reciprocal Rank Fusion (RRF)** para maior precisão jurídica.
- **Reescrita de Perguntas com Contexto:**
  - Perguntas de seguimento no chat são reescritas automaticamente com base no histórico recente para manter a precisão da pesquisa.
- **Gestão de Documentos (`pages/1_Documentos.py`):**
  - Upload múltiplo de PDFs, visualização da contagem de trechos por documento e remoção sincronizada diretamente no Supabase.
- **Pronto para a Nuvem:**
  - Deploy contínuo no **Streamlit Cloud** com persistência garantida no **Supabase** (sem dependência de bases locais como ChromaDB).

---
## Arquitetura do Projeto

```text
assistente-rag-legislacao/
├── app.py                  # Interface principal do chat RAG
├── pages/
│   └── 1_Documentos.py     # Upload, indexação (com/sem OCR) e remoção de PDFs
├── core/
│   ├── ingestao.py         # Leitura de PDF, OCR Gemini, embeddings em lote e escrita no Supabase
│   ├── busca_vetorial.py   # Busca híbrida (pgvector + BM25 + RRF)
│   └── gerador_rag.py      # Reescrita de pergunta, prompt jurídico e geração de respostas
├── requirements.txt        # Dependências Python
├── .env                    # Variáveis locais (não versionado)
└── README.md               # Documentação do projeto
```
## Tecnologias Utilizadas

- **Interface & Deploy:** Streamlit / Streamlit Cloud
- **LLM & Embeddings:** Google GenAI (`gemini-3.5-flash-lite` e `gemini-embedding-001`)
- **Base de Dados Vetorial:** Supabase (PostgreSQL + `pgvector`)
- **Processamento de Texto:** `pypdf` e `rank-bm25`
- **Conector SQL:** `psycopg2-binary`

---

## Configuração da Base de Dados (Supabase)

No **SQL Editor** do teu projeto Supabase, executa:

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS legislacao_docs (
    id TEXT PRIMARY KEY,
    fonte TEXT NOT NULL,
    pagina INT NOT NULL,
    conteudo TEXT NOT NULL,
    embedding VECTOR(3072)
);

CREATE INDEX IF NOT EXISTS idx_legislacao_fonte ON legislacao_docs (fonte);

## Documentação Completa

Podes descarregar a documentação técnica detalhada aqui: data/documentos/Documentação Técnica - Assistente RAG de Legislação Angolana.pdf (data/documentos/Documentação Técnica - Assistente RAG de Legislação Angolana.pdf)
