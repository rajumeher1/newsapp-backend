# fetchnews/rss_fetcher.py

from __future__ import annotations

import calendar
import logging
from datetime import datetime, timezone
from typing import Optional

import feedparser
import requests
from bs4 import BeautifulSoup

from fetchnews.config import ENTRIES_PER_FEED, HEADERS, REQUEST_TIMEOUT

logger = logging.getLogger(__name__)


def _published_struct(entry):
    return entry.get("published_parsed") or entry.get("updated_parsed")


def _entry_timestamp(entry) -> int:
    """Sortable publish time. Entries without a date sort last instead of crashing."""
    parsed = _published_struct(entry)
    return calendar.timegm(parsed) if parsed else 0


def get_published_at(entry) -> Optional[str]:
    """Publish time as an ISO-8601 UTC string (what Postgres timestamptz expects)."""
    parsed = _published_struct(entry)
    if not parsed:
        return None
    return datetime.fromtimestamp(calendar.timegm(parsed), tz=timezone.utc).isoformat()


def get_feed_entries(rss_url: str, limit: int = ENTRIES_PER_FEED) -> list:
    """Download one RSS feed and return its newest `limit` entries ([] on any problem)."""
    try:
        response = requests.get(rss_url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
    except requests.RequestException as exc:
        logger.error("Error fetching RSS feed %s: %s", rss_url, exc)
        return []

    if response.status_code != 200:
        logger.error("HTTP %s for %s", response.status_code, rss_url)
        return []

    feed = feedparser.parse(response.content)

    if not feed.entries:
        if b"Access Denied" in response.content:
            logger.warning("Blocked by server (likely bot protection): %s", rss_url)
        else:
            logger.warning("No entries found in feed: %s", rss_url)
        return []

    newest_first = sorted(feed.entries, key=_entry_timestamp, reverse=True)
    return newest_first[:limit]


def get_image_url(item) -> Optional[str]:
    """Extract an image URL from a feed item using the common RSS fields."""

    for enclosure in item.get("enclosures") or []:
        href = enclosure.get("href")
        mime = enclosure.get("type") or ""
        # Skip audio/video enclosures (podcasts etc.)
        if href and (not mime or mime.startswith("image/")):
            return href

    for key in ("media_content", "media_thumbnail"):
        media = item.get(key) or []
        if media and media[0].get("url"):
            return media[0]["url"]

    if item.get("fullimage"):
        return item["fullimage"]

    # content:encoded / content
    for content in item.get("content") or []:
        soup = BeautifulSoup(content.get("value", ""), "html.parser")
        img = soup.find("img")
        if img and img.get("src"):
            return img["src"]

    return None
