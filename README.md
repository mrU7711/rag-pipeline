# RAG Pipeline

Retrieval-Augmented Generation pipeline combining vector similarity search with LLM generation for knowledge-grounded question answering.

## Project Structure

```
rag-pipeline/
├── src/
│   ├── document_loader.py   # Document loading and parsing
│   ├── chunker.py           # Text chunking strategies
│   ├── embedder.py          # Text embedding generation
│   ├── vectorstore.py       # Vector database operations
│   ├── retriever.py         # Similarity search retrieval
│   ├── generator.py         # LLM response generation
│   ├── pipeline.py          # RAG pipeline orchestrator
│   └── utils.py             # Utility functions
├── tests/
│   ├── test_chunker.py
│   └── test_retriever.py
├── config/config.yaml
├── data/documents.json
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/mrU7711/rag-pipeline.git
cd rag-pipeline
pip install -r requirements.txt
```

## Usage

```python
from src.pipeline import RAGPipeline
pipeline = RAGPipeline("config/config.yaml")
answer = pipeline.query("What is deep learning?")
```

## Architecture

1. **Ingest**: Load documents and split into chunks
2. **Embed**: Generate embeddings with Sentence-BERT
3. **Store**: Index in ChromaDB vector database
4. **Retrieve**: Find relevant chunks via similarity search
5. **Generate**: Synthesize answer using LLM + context

## License

MIT License
