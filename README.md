# 🏈 NFL Analytics RAG Explorer

An intelligent, multi-agent sports analytics platform that combines **structured play-by-play data** (SQL) with **unstructured scouting reports** (Vector Search). Built with LangGraph, it automatically routes queries to the most relevant data source to provide context-aware NFL insights.

## 🌟 Features

* **Intelligent Routing:** Dynamically routes questions to either a SQL Database (for stats) or a Vector Store (for traits).
* **Hybrid Analysis:** Capable of synthesizing answers that combine hard stats with qualitative scouting context.
* **SQL Agent:** Automated text-to-SQL generation against 2024 NFL play-by-play data.
* **RAG Agent:** Semantic search over player scouting reports using **Qdrant** and **Sentence Transformers**.
* **Automated Evals:** Built-in evaluation suite using **DeepEval** to measure Faithfulness and Relevancy.

## 🛠️ Tech Stack

* **Orchestration:** [LangGraph](https://www.google.com/search?q=https://python.langchain.com/docs/langgraph) (Stateful multi-agent workflows)
* **UI Framework:** [Streamlit](https://streamlit.io/)
* **Vector Database:** [Qdrant](https://qdrant.tech/)
* **Structured Database:** SQLite (SQLAlchemy)
* **Models:** OpenAI GPT-4o, `all-MiniLM-L6-v2` (Embeddings)
* **Package Manager:** `uv` (Fastest Python dependency management)

## 🚀 Getting Started

### 1. Prerequisites

* Python 3.11+
* [uv](https://github.com/astral-sh/uv) installed
* OpenAI API Key

### 2. Installation

```bash
git clone https://github.com/eddy1759/nfl_rag_explorer.git
cd nfl_rag_explorer
uv venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
uv pip install -r pyproject.toml

```

### 3. Environment Setup

Create a `.env` file in the root directory:

```ini
OPENAI_API_KEY=your_key_here
QDRANT_URL=http://localhost:6333

```

### 4. Data Ingestion

You must populate the databases before running the app:

```bash
# Ingest 2024 Play-by-Play stats
uv run python src/ingestion/ingest_stats.py

# Ingest Scouting Reports into Qdrant
uv run python src/ingestion/ingest_context.py

```

## 🖥️ Usage

Run the Streamlit dashboard:

```bash
uv run streamlit run src/main.py

```

## 🧪 Evaluation

We use **DeepEval** to ensure the agent remains faithful to its sources and relevant to user queries.

```bash
uv run python -m src.evals.evaluate

```

## 🏗️ Project Structure

```text
nfl_rag_explorer/
├── data/               # SQLite database files
├── src/
│   ├── evals/          # DeepEval test cases & metrics
│   ├── graph/          # LangGraph state and node logic
│   ├── ingestion/      # Data loading scripts (SQL & Qdrant)
│   └── main.py         # Streamlit UI
├── pyproject.toml      # Dependency management
└── .env                # Configuration (Secrets)

```

---