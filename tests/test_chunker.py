"""Tests for text chunker."""

import pytest
from src.chunker import RecursiveChunker


class TestRecursiveChunker:
    def test_basic_chunking(self):
        chunker = RecursiveChunker(chunk_size=20, chunk_overlap=5)
        text = "a " * 50
        chunks = chunker.chunk(text)
        assert len(chunks) > 1

    def test_small_text(self):
        chunker = RecursiveChunker(chunk_size=1000)
        chunks = chunker.chunk("Hello world")
        assert len(chunks) == 1

    def test_overlap(self):
        chunker = RecursiveChunker(chunk_size=10, chunk_overlap=3)
        chunks = chunker.chunk("abcdefghijklmnop")
        assert len(chunks) >= 2
