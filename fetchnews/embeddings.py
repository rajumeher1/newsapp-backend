# fetchnews/embeddings.py

from __future__ import annotations

from fetchnews.models import SentenceEmbedder


def create_embedding(text: str) -> list[float]:
    """
    Create a normalized semantic embedding (384 floats) for `text`.

    Used for both titles and title+summary text, so the vectors live in the
    same space and cosine similarity (computed by Postgres) is meaningful.
    """
    model = SentenceEmbedder.get()
    return model.encode(text, normalize_embeddings=True).tolist()
