"""Document retrieval using vector similarity."""

from src.vectorstore import SimpleVectorStore
from src.embedder import SentenceEmbedder


class Retriever:
    """Retrieve relevant documents for a query."""

    def __init__(self, vectorstore, embedder, top_k=3):
        self.vectorstore = vectorstore
        self.embedder = embedder
        self.top_k = top_k

    def retrieve(self, query):
        """Retrieve relevant chunks for a query."""
        query_emb = self.embedder.embed_query(query)
        results = self.vectorstore.search(query_emb, top_k=self.top_k)
        return results

    def format_context(self, results):
        """Format retrieved results into context string."""
        context = "\n\n".join([r["document"] for r in results])
        return context
