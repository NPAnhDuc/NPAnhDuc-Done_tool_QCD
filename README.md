<div align="center">

# 🔎 QCD Tool — Jira Duplicate Bug Detector

Find **duplicate bug tickets** before they are filed — vector search + LLM reranking over Jira.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-DC244C?style=flat-square&logo=qdrant&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-000000?style=flat-square&logo=ollama&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)

</div>

### ⚙️ Pipeline

```
Jira (REST / MCP) ──► embeddings ──► Qdrant ──► hybrid score (semantic + lexical) ──► LLM rerank ──► duplicates
```

### 🧬 Versions

| File | Stack |
|---|---|
| `appVTDB.py` · `appVTDB_v2.py` | ChromaDB + Gemini embeddings |
| `appVTDB_v3_local.py` | Fully local (Ollama) |
| `appVTDB_v5_vllm_qdrant.py` | **Latest** — Qdrant + vLLM endpoint |
| `jira_mcp_server.py` | Jira MCP server for agents |

### 🚀 Run

```bash
cp .env.example .env        # fill in Jira + model settings
pip install -r requirements.txt
streamlit run appVTDB_v5_vllm_qdrant.py
# or: docker compose up
```

📘 Full guide: [`HuongDan.md`](HuongDan.md) · Local Ollama setup: [`Setup_Ollama_Home_Host.md`](Setup_Ollama_Home_Host.md)
