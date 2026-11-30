# 🤖 Asterline AI Assistant — Multi-Agent RAG System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://agenticrag07.streamlit.app/)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/karthikmuramshetty/Rag-Agent)

> 🌐 **Live Application URL:** [https://agenticrag07.streamlit.app/](https://agenticrag07.streamlit.app/)

A modular, production-ready **Retrieval-Augmented Generation (RAG)** application built with a **Multi-Agent** architecture, local vector embeddings, and a clean **WhatsApp-style conversational interface**.

---

## 📌 Project Overview

This project implements an end-to-end question-answering assistant for **Asterline Labs** internal documentation. It processes 75 authoritative document chunks across 25 technical documents (pricing, engineering runbooks, incident reports, release notes, and company policies).

### Key Features
* 💬 **WhatsApp-Style UI**: Modern messaging chat interface with right-aligned user bubbles and left-aligned assistant bubbles.
* 👥 **Three-Agent Orchestrator**:
  * **Research Agent**: Retrieves the top relevant document chunks from ChromaDB using semantic similarity.
  * **Verification Agent**: Inspects retrieved evidence, detects cross-category conflicts, and checks document published dates for policy precedence.
  * **Answer Agent**: Synthesizes the verified context and generates accurate, natural responses via Google Gemini.
* 🛡️ **Self-Healing Vector Database**: Automatically initializes and populates the ChromaDB index from `data/embeddings.jsonl` on first cloud run.
* ⚡ **Zero-Clutter Responses**: Direct conversational answers without raw chunk IDs, citations, or technical metadata in the chat.
* 🔄 **Model Failover**: Automatically falls back between `gemini-2.5-flash` and `gemini-3.5-flash` during peak traffic spikes.

---

## 🏗️ System Architecture

```text
User Question
      │
      ▼
┌────────────────────────────────────────────────────────┐
│               Asterline AI Assistant                   │
│                                                        │
│  1. Research Agent                                     │
│     └── Query Embedding (BGE-small 384-dim)            │
│     └── ChromaDB Vector Search (Top-3 nearest chunks)  │
│                                                        │
│  2. Verification Agent                                 │
│     └── Cross-category inspection                      │
│     └── Date-based conflict resolution & precedence    │
│                                                        │
│  3. Answer Agent                                       │
│     └── Prompt Augmentation with verified context      │
│     └── Google Gemini (Fast, Grounded Synthesis)       │
└────────────────────────────────────────────────────────┘
      │
      ▼
Clean Conversational Answer
```

---

## 📂 Project Structure

```text
Rag-Agent/
├── config.py                 # Central configuration (paths, model names, BGE constants)
├── app.py                    # Streamlit Web App entry point (WhatsApp-style UI)
├── requirements.txt          # Python dependencies
├── README.md                 # Complete project documentation
├── .env.example              # Template for environment variables
├── .gitignore                # Git ignore rules (.env, chroma_db, cache)
│
├── data/                     # 📂 Dataset and vector records
│   ├── corpus.jsonl          # Raw authoritative documents (75 chunks, 25 docs)
│   ├── chunks.jsonl          # Stage 1: Document chunks with metadata
│   └── embeddings.jsonl      # Stage 2: 384-dimensional embedding vectors
│
├── chroma_db/                # 📂 ChromaDB local vector database (git-ignored)
│
├── pipeline/                 # 📂 RAG Pipeline stages (modular & self-contained)
│   ├── __init__.py           # Package exports for pipeline functions
│   ├── chunking.py           # Stage 1: Document chunking
│   ├── embedding.py          # Stage 2: Vector embedding generation (BGE-small)
│   ├── vector_store.py       # Stage 3: ChromaDB storage & upsert logic
│   ├── user_query.py         # Stage 4: User question input and validation
│   ├── query_embedding.py    # Stage 5: Query embedding generation
│   ├── retrieval.py          # Stage 6: Similarity search and retrieval CLI
│   ├── prompt_augmentation.py# Stage 7: Context & prompt building (auto DB init)
│   ├── llm_generation.py     # Stage 8: Gemini API generation with fallback
│   └── final_answer.py       # Stage 9: Terminal response presenter
│
└── agents/                   # 📂 Multi-Agent system
    ├── __init__.py           # Package exports for agents
    └── agents.py             # Research, Verification, and Answer agents
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/karthikmuramshetty/Rag-Agent.git
cd Rag-Agent
```

### 2. Create and Activate a Virtual Environment
```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Your API Key
1. Get a free Gemini API key from [Google AI Studio](https://aistudio.google.com).
2. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
3. Open `.env` and add your key:
   ```text
   GEMINI_API_KEY=your_actual_api_key_here
   ```

---

## 🚀 Running the Web Application

Launch the Streamlit web application:

```bash
python -m streamlit run app.py
```

Open your browser and navigate to:
👉 **[http://localhost:8501](http://localhost:8501)**

---

## 🧪 Testing Individual Pipeline Stages (CLI)

Each stage of the RAG pipeline can also be run independently from the terminal:

| Stage | Command | Description |
|---|---|---|
| **Chunking** | `python pipeline/chunking.py` | Loads `data/corpus.jsonl` and validates chunks |
| **Embeddings** | `python pipeline/embedding.py` | Generates 384-dim BGE vectors into `data/embeddings.jsonl` |
| **Vector Store** | `python pipeline/vector_store.py` | Populates and verifies local ChromaDB storage |
| **Query Input** | `python pipeline/user_query.py` | Validates interactive user input |
| **Retrieval** | `python pipeline/retrieval.py "query"` | Tests semantic vector search and rank ordering |
| **Augmentation** | `python pipeline/prompt_augmentation.py "query"` | Previews augmented prompt with context |
| **LLM Generation** | `python pipeline/llm_generation.py "query"` | Generates answer directly via Gemini API |
| **Final Answer CLI** | `python pipeline/final_answer.py "query"` | Runs full pipeline and outputs formatted CLI answer |

---

## 💬 Sample Questions to Try

* **Pricing**: *"What is the monthly price of the Team plan?"*
* **Policy Precedence**: *"What is the weekly on-call stipend?"*
  *(Tests policy update: Handbook $175 superseding older Runbook $140)*
* **Architecture**: *"What is the maximum query timeout in AQL?"*
* **Outages**: *"What caused the INC-2025-08 ingestion outage?"*
* **Negative Test**: *"Who is the CEO of Asterline Labs?"*
  *(Correctly returns: "This information is not available in the provided documents.")*

---

## ☁️ Deployment (Free on Streamlit Community Cloud)

1. Fork or push this repository to your GitHub account.
2. Visit **[share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.
3. Click **"New app"** and select:
   * **Repository**: `karthikmuramshetty/Rag-Agent`
   * **Branch**: `main`
   * **Main file path**: `app.py`
4. Under **Advanced settings** ➔ **Secrets**, paste your key:
   ```toml
   GEMINI_API_KEY = "your_actual_api_key_here"
   ```
5. Click **"Deploy"**! Your app will be live with a shareable public URL.
