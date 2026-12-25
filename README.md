# Assistente RAG de Legislação Angolana

Assistente jurídico e documental inteligente construído com **Python**, **Streamlit**, **Google Gemini API** e **Supabase (PostgreSQL + pgvector)**. Permite carregar ficheiros PDF (leis, regulamentos, decretos e Diários da República), indexá-los numa base de dados vetorial persistente e fazer perguntas em linguagem natural com respostas fundamentadas e citação exata da fonte e página.

---

## Funcionalidades Principais

- **Ingestão Inteligente de PDFs:**
  - Extração rápida de texto selecionável com `pypdf`.
  - **OCR Automático via Gemini (`gemini-3.5-flash-lite`)** para PDFs digitalizados/imagem.
  - Divisão otimizada em trechos (*chunks* de 2500 caracteres com sobreposição de 300) e geração de *embeddings* em lote (`gemini-embedding-001`, 3072 dimensões, `batch_size=20`).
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
├── data/
│   └── documentos/         # Documentos PDF e documentação técnica
├── requirements.txt        # Dependências Python
├── .env                    # Variáveis locais (não versionado)
└── README.txt              # Documentação do projeto
```

---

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
```

---

## Como Executar Localmente

1. **Clonar o repositório e ativar o ambiente virtual:**
   ```bash
   git clone https://github.com/TitoMario/assistente-rag-legislacao.git
   cd assistente-rag-legislacao
   python -m venv venv
   ```
   - PowerShell: `.\venv\Scripts\Activate.ps1`
   - CMD: `venv\Scripts\activate.bat`

2. **Instalar as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configurar o ficheiro `.env` na raiz do projeto:**
   ```env
   GEMINI_API_KEY=a_tua_chave_gemini
   DATABASE_URL=postgresql://postgres.SEU_PROJECT_REF:TUA_SENHA@aws-0-eu-west-1.pooler.supabase.com:5432/postgres?sslmode=require
   ```

4. **Iniciar a aplicação:**
   ```bash
   python -m streamlit run app.py
   ```

---

## Deploy no Streamlit Cloud

1. Envia o código para o GitHub (garantindo que `.env` e `venv/` estão no `.gitignore`).
2. Acede a `share.streamlit.io` e seleciona `app.py` como ficheiro principal.
3. Em **Settings → Secrets**, adiciona:
   ```toml
   GEMINI_API_KEY = "a_tua_chave_gemini"
   DATABASE_URL = "postgresql://postgres.SEU_PROJECT_REF:TUA_SENHA@aws-0-eu-west-1.pooler.supabase.com:5432/postgres?sslmode=require"
   ```

---

## Documentação Completa

Podes consultar a documentação técnica detalhada aqui:
[Documentação Técnica (PDF)](<data/documentos/Documentação Técnica - Assistente RAG de Legislação Angolana.pdf>)

---

## Autor

Desenvolvido por **Nelson Tito Mário** ([GitHub: TitoMario](https://github.com/TitoMario)).
