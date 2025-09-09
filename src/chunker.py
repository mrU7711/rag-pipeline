"""Text chunking strategies for RAG."""


class RecursiveChunker:
    """Split text into overlapping chunks."""

    def __init__(self, chunk_size=500, chunk_overlap=50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, text):
        """Split text into chunks with overlap."""
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            if chunk.strip():
                chunks.append(chunk.strip())
            start += self.chunk_size - self.chunk_overlap
        return chunks

    def chunk_documents(self, texts):
        """Chunk multiple documents."""
        all_chunks = []
        for text in texts:
            all_chunks.extend(self.chunk(text))
        return all_chunks
