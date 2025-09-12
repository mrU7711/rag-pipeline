"""RAG utility functions."""

def count_tokens(text, method="words"):
    """Approximate token count."""
    if method == "words":
        return len(text.split())
    return len(text) // 4
