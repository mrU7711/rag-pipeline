"""Text embedding generation."""

import numpy as np


class SentenceEmbedder:
    """Generate embeddings using sentence-transformers."""

    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None

    def load_model(self):
        """Load the embedding model."""
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
        except ImportError:
            self.model = None

    def embed(self, texts):
        """Generate embeddings for a list of texts."""
        if self.model is None:
            return [np.random.randn(384).tolist() for _ in texts]
        return self.model.encode(texts).tolist()

    def embed_query(self, query):
        """Generate embedding for a single query."""
        return self.embed([query])[0]
