# fetchnews/article_creator.py

from __future__ import annotations

import logging
from typing import Optional

from fetchnews import db
from fetchnews.classifier import classifier
from fetchnews.config import CONTENT_DUPLICATE_THRESHOLD, TITLE_DUPLICATE_THRESHOLD
from fetchnews.embeddings import create_embedding
from fetchnews.rss_fetcher import get_image_url, get_published_at
from fetchnews.summarizer import summarizer

logger = logging.getLogger(__name__)


def process_item(item, source: str) -> Optional[dict]:
    """
    Turn one RSS entry into an article ready to store, or return None to skip it.

    Cheap checks run first so the expensive models only run when needed:
      1. title/link present
      2. title-only duplicate check (small embedding, one DB query)
      3. download + summarize the article          <- expensive
      4. classify and embed title+summary
      5. content duplicate check
    """
    link = item.get("link")
    title = (item.get("title") or "").strip()

    # 1. Fast filters
    if not title or not link:
        return None

    # 2. Cheap duplicate check on the title alone
    title_embedding = create_embedding(title)

    match = db.find_similar_article(
        title_embedding, threshold=TITLE_DUPLICATE_THRESHOLD, use_title=True
    )
    if match:
        logger.info("Skipping %r: similar title to %r", title, match["title"])
        return None

    # 3. Heavy NLP pipeline
    summary = summarizer(link)
    if not summary:
        return None

    text = f"{title}. {summary}"

    # 4. Classification + embedding of the full text
    categories = classifier(text)
    embedding = create_embedding(text)

    # 5. Content duplicate check (catches same story with a different headline)
    match = db.find_similar_article(
        embedding, threshold=CONTENT_DUPLICATE_THRESHOLD, use_title=False
    )
    if match:
        logger.info("Skipping %r: similar content to %r", title, match["title"])
        return None

    return {
        "title": title,
        "summary": summary,
        "link": link,
        "image": get_image_url(item),
        "source": source,
        "category": categories,
        "published_at": get_published_at(item),
        "embedding": embedding,
        "title_embedding": title_embedding,
    }
