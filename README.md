# backend-newsapp

A batch job that turns RSS feeds into summarized, categorized news and stores it in
Supabase. It runs in GitHub Actions (`.github/workflows/rss-fetcher.yml`) every 6 hours
and can also be started by hand from the Actions tab.

## What a run does (`cron/main.py`)

1. Fetch the newest `ENTRIES_PER_FEED` (3) entries from every feed in `fetchnews/config.py`.
2. One query drops links that are already stored.
3. For each remaining entry (`fetchnews/article_creator.py`), cheapest checks first:
   1. title embedding vs. recent titles in the database → skip near-duplicates
   2. download the page and summarize it (BART)
   3. classify into categories (zero-shot BART-MNLI) and embed title + summary (MiniLM)
   4. title + summary embedding vs. recent articles → skip same-story-different-headline
   5. store the article **immediately** (a crash later loses nothing)
4. Delete articles older than `RETENTION_DAYS` (30) so the database stays small.

Duplicate detection runs inside Postgres with pgvector (`match_similar_articles` in
`supabase/schema.sql`), so it stays fast no matter how many articles are stored.

## Setup

1. Run `supabase/schema.sql` once in the Supabase SQL Editor.
2. Add the GitHub secrets `SUPABASE_URL`, `SUPABASE_SERVICE_KEY` (and optionally `HF_TOKEN`).

### Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env        # then fill in SUPABASE_URL and SUPABASE_SERVICE_KEY
python -m cron.main
```

### Tests

```bash
pytest
```

The tests mock the ML models, so they're fast and need no downloads. They cover the
database layer, RSS parsing and the pipeline's control flow.

## Configuration

All optional, set as environment variables (see `.env.example`):

| Variable | Default | Meaning |
|---|---|---|
| `ENTRIES_PER_FEED` | 3 | newest entries read per feed per run |
| `RETENTION_DAYS` | 30 | older articles are deleted |
| `DEDUP_LOOKBACK_DAYS` | 7 | how far back duplicates are looked for |
| `TITLE_DUPLICATE_THRESHOLD` | 0.85 | cosine similarity above which two titles count as the same story |
| `CONTENT_DUPLICATE_THRESHOLD` | 0.85 | same, for title + summary |

To add or remove a news source, edit `RSS_FEEDS` in `fetchnews/config.py`.
To change the categories, edit `CATEGORY_LABELS` in `fetchnews/classifier.py` and
`CATEGORY_ORDER` in the frontend's `src/lib/articles.js` (plus a category image).

## Notes

- `fetchnews/paraphraser.py` is not used by the pipeline (title paraphrasing was switched
  off earlier); it's kept in case you want it back.
- Changing the embedding model means changing the `vector(384)` size in the schema and
  re-embedding stored articles.
