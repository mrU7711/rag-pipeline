"""Document loading and parsing."""

import json


def load_json_documents(filepath):
    """Load documents from JSON file."""
    with open(filepath, "r") as f:
        docs = json.load(f)
    return docs


def load_text_file(filepath):
    """Load a plain text document."""
    with open(filepath, "r") as f:
        return f.read()


def extract_text(documents):
    """Extract text content from document objects."""
    texts = []
    for doc in documents:
        text = doc.get("content", "")
        title = doc.get("title", "")
        if title:
            text = f"{title}\n\n{text}"
        texts.append(text)
    return texts
