"""Retrievers find chunks for a question.

Create them with `embedder` plus their own settings, then call `index(chunks)` once and
`search(question, top_k) -> list[Chunk]`, best chunk first.
"""
