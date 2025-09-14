"""Tests for retriever."""

import pytest
import numpy as np
from src.vectorstore import SimpleVectorStore


class TestVectorStore:
    def test_add_and_search(self):
        store = SimpleVectorStore()
        store.add(["doc1", "doc2"], [[1, 0, 0], [0, 1, 0]])
        results = store.search([0.9, 0.1, 0], top_k=1)
        assert results[0]["document"] == "doc1"

    def test_empty_store(self):
        store = SimpleVectorStore()
        results = store.search([1, 0], top_k=3)
        assert len(results) == 0

    def test_count(self):
        store = SimpleVectorStore()
        store.add(["a", "b"], [[1, 0], [0, 1]])
        assert store.count() == 2
