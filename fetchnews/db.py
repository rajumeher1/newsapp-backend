# fetchnews/db.py
"""
All database access for the pipeline lives here (Supabase / Postgres).

The functions are intentionally small so the rest of the code never needs to
know anything about Supabase.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Iterable, Optional, Sequence

from supabase import Client, create_client

from fetchnews import config

logger = logging.getLogger(__name__)

# Keep request URLs short: `link IN (...)` goes into the query string.
_LINK_CHUNK_SIZE = 10


@lru_cache(maxsize=1)
def get_client() -> Client:
    """Create the Supabase client once, with a clear error if it's not configured."""
    if not config.SUPABASE_URL or not config.SUPABASE_SERVICE_KEY:
        raise RuntimeError(
            "SUPABASE_URL and SUPABASE_SERVICE_KEY must be set "
            "(in a local .env file or as GitHub Actions secrets)."
        )
    return create_client(config.SUPABASE_URL, config.SUPABASE_SERVICE_KEY)


def _table():
    return get_client().table(config.ARTICLES_TABLE)


def _chunks(items: Sequence[str], size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def get_existing_links(links: Iterable[str]) -> set[str]:
    """Return the subset of `links` that are already stored."""
    unique = sorted({link for link in links if link})
    found: set[str] = set()

    for chunk in _chunks(unique, _LINK_CHUNK_SIZE):
        rows = _table().select("link").in_("link", chunk).execute().data or []
        found.update(row["link"] for row in rows)

    return found


def find_similar_article(
    embedding: Sequence[float],
    *,
    threshold: float,
    use_title: bool = False,
    lookback_days: Optional[int] = None,
) -> Optional[dict]:
    """
    Ask Postgres (pgvector) for a recent article that is more similar than
    `threshold` to `embedding`. Returns {"id", "title", "similarity"} or None.

    use_title=True compares against the stored title embeddings, otherwise
    against the stored title+summary embeddings.
    """
    response = get_client().rpc(
        "match_similar_articles",
        {
            "query_embedding": list(embedding),
            "similarity_threshold": threshold,
            "lookback_days": lookback_days or config.DEDUP_LOOKBACK_DAYS,
            "use_title": use_title,
        },
    ).execute()

    rows = response.data or []
    return rows[0] if rows else None


def save_article(article: dict) -> bool:
    """
    Insert one article. Returns False (instead of raising) if an article with
    the same link already exists.
    """
    response = _table().upsert(
        article,
        on_conflict="link",
        ignore_duplicates=True,
    ).execute()

    return bool(response.data)


def delete_old_articles(days: Optional[int] = None) -> int:
    """Delete articles older than `days` (default: RETENTION_DAYS). Returns how many."""
    days = days if days is not None else config.RETENTION_DAYS
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)

    response = (
        _table()
        .delete(count="exact")
        .lt("created_at", cutoff.isoformat())
        .execute()
    )
    return response.count if response.count is not None else len(response.data or [])


def count_articles() -> int:
    response = _table().select("id", count="exact").limit(1).execute()
    return response.count or 0
