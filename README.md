# 📄 Research Lens - Manual RAG Question Answering System

A Retrieval-Augmented Generation (RAG) application built from scratch using Python and Streamlit that allows users to upload research papers (PDFs) and ask natural language questions about their content.

Unlike framework-based implementations (LangChain, LlamaIndex, etc.), this project implements the complete RAG pipeline manually to demonstrate a deeper understanding of retrieval, embeddings, similarity search, and extractive question answering.

---

## 🚀 Features

- Upload research papers in PDF format
- Automatic text extraction
- Intelligent text chunking with overlap
- Semantic embeddings using BGE embedding model
- Manual cosine similarity retrieval
- Top-K document retrieval
- Extractive Question Answering using a Hugging Face QA model
- Confidence score for retrieved answers
- Interactive Streamlit interface
- Displays retrieved chunks and answer source

---

# 🏗️ System Architecture

```
                    PDF
                     │
                     ▼
            Text Extraction
                     │
                     ▼
              Text Cleaning
                     │
                     ▼
        Chunking with Overlap
                     │
                     ▼
          Embedding Generation
                     │
                     ▼
          Embedded Chunk Store
                     │
────────────────────────────────────────────

User Question
       │
       ▼
Question Embedding
       │
       ▼
Manual Cosine Similarity Search
       │
       ▼
Top-K Relevant Chunks
       │
       ▼
Question Answering Model
       │
       ▼
Best Answer Selection
       │
       ▼
Display Answer + Confidence + Source
```

---

# 📂 Project Structure

```
ResearchLens/

│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── rag/
│   ├── __init__.py
│   ├── chunking.py
│   ├── embedding.py
│   ├── pdf_loader.py
│   ├── pipeline.py
│   ├── reader.py
│   ├── retrieval.py
│   └── utils.py
│
└── uploaded_pdfs/
```

---

# ⚙️ Technologies Used

- Python
- Streamlit
- PyTorch
- Hugging Face Transformers
- BGE Embedding Model
- NumPy
- Pandas
- PyMuPDF (fitz)

---

# 🧠 RAG Pipeline

### 1. Document Processing

- Upload PDF
- Extract text
- Clean text
- Split into overlapping chunks

### 2. Embedding Generation

Each chunk is converted into a dense vector representation using the BGE embedding model.

### 3. Retrieval

For every user question:

- Generate question embedding
- Compute cosine similarity with every chunk
- Retrieve Top-K relevant chunks

### 4. Question Answering

Each retrieved chunk is passed to a Hugging Face Question Answering model.

The model predicts:

- Start Position
- End Position
- Span Score

The answer with the highest confidence score is selected.

---

# 📊 Current Workflow

```
Upload PDF
      │
      ▼
Process Document
      │
      ▼
Generate Embeddings
      │
      ▼
Ask Question
      │
      ▼
Retrieve Top-K Chunks
      │
      ▼
Extract Answers
      │
      ▼
Display Best Answer
```

---

# ▶️ Installation

Clone the repository

```bash
git clone https://github.com/DeekshaChat/ResearchLens.git

cd ResearchLens
```

Create a virtual environment

### Windows

```bash
python -m venv .venv

.venv\Scripts\activate
```

### macOS/Linux

```bash
python3 -m venv .venv

source .venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run the Application

```bash
streamlit run app.py
```

---

# 💻 Example Usage

1. Upload a research paper.
2. Wait for indexing to complete.
3. Enter a question.
4. Click **Ask Question**.
5. View:

- Best Answer
- Confidence Score
- Source Page
- Retrieved Chunks

---

# 📈 Future Improvements

- Multi-document support
- FAISS vector database
- Hybrid Search (BM25 + Dense Retrieval)
- Cross-Encoder Re-ranking
- Conversation Memory
- Answer Highlighting
- Citation Generation
- Docker Support
- Cloud Deployment

---

# 🎯 Learning Objectives

This project demonstrates practical understanding of:

- Retrieval-Augmented Generation (RAG)
- Semantic Search
- Dense Vector Embeddings
- Cosine Similarity Retrieval
- Extractive Question Answering
- Streamlit Application Development
- Modular Python Architecture

---

# 📌 Note

This project intentionally implements the RAG pipeline manually instead of relying on high-level orchestration frameworks. The goal is to understand and demonstrate the core building blocks of modern retrieval-augmented systems.

