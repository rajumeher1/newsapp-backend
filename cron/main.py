# cron/main.py
"""
Fetch -> summarize -> classify -> de-duplicate -> store.

Run locally or in GitHub Actions with:   python -m cron.main
"""

from __future__ import annotations

import logging
import sys

from fetchnews import db
from fetchnews.article_creator import process_item
from fetchnews.config import RETENTION_DAYS, RSS_FEEDS
from fetchnews.rss_fetcher import get_feed_entries

logger = logging.getLogger("cron")


def collect_candidates() -> list[tuple[str, dict]]:
    """Newest entries from every feed, de-duplicated by link, as (source, entry)."""
    candidates: dict[str, tuple[str, dict]] = {}

    for source, url in RSS_FEEDS.items():
        logger.info("Fetching: %s", source)

        for entry in get_feed_entries(url):
            link = entry.get("link")
            if link and link not in candidates:
                candidates[link] = (source, entry)

    return list(candidates.values())


def run() -> int:
    candidates = collect_candidates()

    if not candidates:
        logger.error("No entries could be fetched from any feed")
        return 1

    # One cheap query to drop everything we already stored
    already_stored = db.get_existing_links(entry["link"] for _, entry in candidates)
    fresh = [(s, e) for s, e in candidates if e["link"] not in already_stored]

    logger.info(
        "%d entries fetched, %d already stored, %d to process",
        len(candidates), len(already_stored), len(fresh),
    )

    saved = skipped = failed = 0

    for source, entry in fresh:
        try:
            article = process_item(entry, source)

            if article is None:
                skipped += 1
                continue

            # Saved immediately (not at the end), so a crash later in the run
            # loses nothing, and the next item's duplicate check sees it.
            if db.save_article(article):
                saved += 1
                logger.info("Saved [%s] %s", source, article["title"])
            else:
                skipped += 1

        except Exception:  # noqa: BLE001 - keep going with the other articles
            failed += 1
            logger.exception("Error processing item from %s", source)

    deleted = db.delete_old_articles()

    logger.info(
        "Done: %d saved, %d skipped, %d failed, %d older than %d days deleted, %d total in DB",
        saved, skipped, failed, deleted, RETENTION_DAYS, db.count_articles(),
    )
    return 0


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("httpx", "httpcore", "sentence_transformers", "transformers", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    sys.exit(run())


if __name__ == "__main__":
    main()
