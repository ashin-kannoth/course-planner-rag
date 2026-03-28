# Course Planning RAG Assistant

An AI-powered Prerequisite & Course Planning Assistant built with LangChain, FAISS, and Flan-T5.
Answers student course-planning questions strictly grounded in catalog documents.

---

## Features
- Prerequisite eligibility checking with citations
- Multi-hop course plan generation
- Program/policy information retrieval
- Safe abstention for out-of-catalog queries
- Mandatory output format with clarifying questions and assumptions

---

## Project Structure
```
course-planner-rag/
├── data/                  # Catalog .txt files
│   ├── courses.txt
│   ├── program.txt
│   └── academic_policy.txt
├── src/
│   ├── ingest.py          # RAG pipeline (load, chunk, embed, retrieve, answer)
│   └── evaluation.py      # 25-query test set with metrics
├── README.md
└── requirements.txt
```

---

## Setup

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/course-planner-rag.git
cd course-planner-rag
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run evaluation
```bash
cd src
python evaluation.py
```

---

## Evaluation Results

| Metric | Score |
|---|---|
| Eligibility Accuracy | 100% |
| Citation Coverage | 100% |
| Abstention Accuracy | 100% |

---

## Architecture
```
.txt Catalog Files
      ↓
Document Loader
      ↓
RecursiveCharacterTextSplitter (chunk=500, overlap=100)
      ↓
HuggingFace Embeddings (all-mpnet-base-v2)
      ↓
FAISS Vector Store
      ↓
Rule-based Router
   ├── Eligibility → extract_prerequisites + compare
   ├── Plan        → recursive prereq chain resolver
   ├── Info        → keyword-filtered policy retrieval
   └── Unknown     → safe abstention
      ↓
Structured Output (Answer / Why / Citations / Clarifying Questions / Assumptions)
```

---

## Requirements
- Python 3.9+
- torch
- transformers
- langchain
- langchain-community
- langchain-text-splitters
- faiss-cpu
- sentence-transformers

---

## Model
- LLM: `google/flan-t5-base` (local, no API key needed)
- Embeddings: `sentence-transformers/all-mpnet-base-v2`
- Vector Store: FAISS

---

## Output Format
Every response follows the mandatory format:
```
Answer / Plan:
Why:
Citations:
Clarifying Questions:
Assumptions / Not in Catalog:
```
```

---

## Step 4 — Create requirements.txt
Create `requirements.txt` in your project root:
```
torch
transformers
langchain
langchain-community
langchain-text-splitters
faiss-cpu
sentence-transformers
