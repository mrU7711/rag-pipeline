"""RAG pipeline orchestrator."""

import yaml
from src.document_loader import load_json_documents, extract_text
from src.chunker import RecursiveChunker
from src.embedder import SentenceEmbedder
from src.vectorstore import SimpleVectorStore
from src.retriever import Retriever
from src.generator import ResponseGenerator


class RAGPipeline:
    """Complete RAG pipeline."""

    def __init__(self, config_path="config/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        emb_cfg = self.config["embedding"]
        self.chunker = RecursiveChunker(emb_cfg["chunk_size"], emb_cfg["chunk_overlap"])
        self.embedder = SentenceEmbedder(emb_cfg["model"])
        self.vectorstore = SimpleVectorStore()
        self.retriever = Retriever(self.vectorstore, self.embedder, self.config["retrieval"]["top_k"])
        self.generator = ResponseGenerator()

    def ingest(self, documents_path):
        """Ingest documents into the vector store."""
        docs = load_json_documents(documents_path)
        texts = extract_text(docs)
        chunks = self.chunker.chunk_documents(texts)
        embeddings = self.embedder.embed(chunks)
        self.vectorstore.add(chunks, embeddings)
        print(f"Ingested {len(chunks)} chunks from {len(docs)} documents.")

    def query(self, question):
        """Answer a question using RAG."""
        results = self.retriever.retrieve(question)
        context = self.retriever.format_context(results)
        answer = self.generator.generate(question, context)
        return {"answer": answer, "sources": results}


if __name__ == "__main__":
    pipe = RAGPipeline()
    pipe.ingest("data/documents.json")
    result = pipe.query("What is deep learning?")
    print(result["answer"])
