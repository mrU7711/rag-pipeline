"""Vector database operations."""

import numpy as np


class SimpleVectorStore:
    """Simple in-memory vector store for prototyping."""

    def __init__(self):
        self.documents = []
        self.embeddings = []

    def add(self, texts, embeddings):
        """Add documents and their embeddings."""
        self.documents.extend(texts)
        self.embeddings.extend(embeddings)

    def search(self, query_embedding, top_k=3):
        """Find most similar documents."""
        if not self.embeddings:
            return []
        query = np.array(query_embedding)
        scores = []
        for i, emb in enumerate(self.embeddings):
            emb = np.array(emb)
            sim = np.dot(query, emb) / (np.linalg.norm(query) * np.linalg.norm(emb) + 1e-8)
            scores.append((i, sim))
        scores.sort(key=lambda x: x[1], reverse=True)
        results = []
        for idx, score in scores[:top_k]:
            results.append({"document": self.documents[idx], "score": float(score)})
        return results

    def count(self):
        return len(self.documents)
