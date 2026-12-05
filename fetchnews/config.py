# fetchnews/config.py

import os

from dotenv import load_dotenv

load_dotenv()  # Load variables from a local .env file (ignored by git)


# ---------------------------------------------------------------------
# Supabase
# ---------------------------------------------------------------------
# Use the SECRET / service_role key here (never the public anon key and never
# in the frontend). It bypasses Row Level Security so the cron can write.
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY")
ARTICLES_TABLE = os.getenv("ARTICLES_TABLE", "articles")


# ---------------------------------------------------------------------
# Pipeline settings (all overridable with environment variables)
# ---------------------------------------------------------------------
# Newest entries to look at per RSS feed on every run
ENTRIES_PER_FEED = int(os.getenv("ENTRIES_PER_FEED", "3"))

# Articles older than this are deleted at the end of each run, which keeps the
# database well inside the 500 MB free tier.
RETENTION_DAYS = int(os.getenv("RETENTION_DAYS", "30"))

# A new article is a duplicate if it is this similar (cosine, 0-1) to an
# article stored in the last DEDUP_LOOKBACK_DAYS days.
DEDUP_LOOKBACK_DAYS = int(os.getenv("DEDUP_LOOKBACK_DAYS", "7"))
TITLE_DUPLICATE_THRESHOLD = float(os.getenv("TITLE_DUPLICATE_THRESHOLD", "0.85"))
CONTENT_DUPLICATE_THRESHOLD = float(os.getenv("CONTENT_DUPLICATE_THRESHOLD", "0.85"))

# Seconds to wait for RSS feeds and article pages
REQUEST_TIMEOUT = 20


# ---------------------------------------------------------------------
# RSS feeds
# ---------------------------------------------------------------------
RSS_FEEDS = {
    "Times of India": "https://timesofindia.indiatimes.com/rssfeedstopstories.cms",
    "Hindustan Times": "https://www.hindustantimes.com/feeds/rss/latest/rssfeed.xml",
    "The Hindu": "https://www.thehindu.com/news/national/feeder/default.rss",
    "ABP Live": "https://news.abplive.com/home/feed",
    "Assam Tribune": "https://assamtribune.com/feed",
    "Live Mint": "https://www.livemint.com/rss/markets",
    "The Economic Times": "https://economictimes.indiatimes.com/news/rssfeeds/1715249553.cms",
    "The Hindu Business Line": "https://www.thehindubusinessline.com/feeder/default.rss",
    "Business Standard": "https://www.business-standard.com/rss/home_page_top_stories.rss",
    "CNBC": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114",
}

# HTTP headers for requests
HEADERS = {
    "User-Agent": "Mozilla/5.0"
}

# Note: HF_TOKEN (optional) is picked up automatically by huggingface_hub and
# only helps avoid rate limits when downloading the ML models.
