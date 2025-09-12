"""LLM response generation for RAG."""


class ResponseGenerator:
    """Generate answers using retrieved context."""

    def __init__(self, model_name="gpt-3.5-turbo", temperature=0.0):
        self.model_name = model_name
        self.temperature = temperature

    def generate(self, query, context):
        """Generate a response given query and context."""
        prompt = f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer based on the context above:"
        return f"[Simulated response for: {query}] Based on the provided context: {context[:100]}..."

    def build_prompt(self, query, context):
        """Build the prompt template."""
        return f"Use the following context to answer the question.\n\nContext:\n{context}\n\nQuestion: {query}\nAnswer:"
