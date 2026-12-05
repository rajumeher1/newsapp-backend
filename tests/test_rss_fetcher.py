from unittest import mock

import feedparser
import requests

from fetchnews import rss_fetcher

RSS = """<?xml version="1.0"?>
<rss version="2.0"><channel><title>t</title>
  <item><title>old</title><link>https://x/old</link><pubDate>Mon, 01 Jan 2024 10:00:00 GMT</pubDate></item>
  <item><title>undated</title><link>https://x/undated</link></item>
  <item><title>new</title><link>https://x/new</link><pubDate>Wed, 03 Jan 2024 10:00:00 GMT</pubDate></item>
  <item><title>mid</title><link>https://x/mid</link><pubDate>Tue, 02 Jan 2024 10:00:00 GMT</pubDate></item>
</channel></rss>"""


def fake_response(body=RSS, status=200):
    resp = mock.Mock()
    resp.status_code = status
    resp.content = body.encode()
    return resp


def test_entries_sorted_newest_first_and_undated_do_not_crash():
    with mock.patch.object(rss_fetcher.requests, "get", return_value=fake_response()):
        entries = rss_fetcher.get_feed_entries("https://feed", limit=10)

    assert [e.title for e in entries] == ["new", "mid", "old", "undated"]


def test_limit_is_respected():
    with mock.patch.object(rss_fetcher.requests, "get", return_value=fake_response()):
        entries = rss_fetcher.get_feed_entries("https://feed", limit=2)

    assert [e.title for e in entries] == ["new", "mid"]


def test_http_error_returns_empty():
    with mock.patch.object(rss_fetcher.requests, "get", return_value=fake_response(status=403)):
        assert rss_fetcher.get_feed_entries("https://feed") == []


def test_network_error_returns_empty():
    with mock.patch.object(
        rss_fetcher.requests, "get", side_effect=requests.ConnectionError("boom")
    ):
        assert rss_fetcher.get_feed_entries("https://feed") == []


def test_blocked_page_returns_empty():
    with mock.patch.object(
        rss_fetcher.requests, "get", return_value=fake_response("<html>Access Denied</html>")
    ):
        assert rss_fetcher.get_feed_entries("https://feed") == []


def test_feed_mentioning_access_denied_in_an_item_is_still_parsed():
    body = RSS.replace("<title>mid</title>", "<title>Access Denied to journalists</title>")
    with mock.patch.object(rss_fetcher.requests, "get", return_value=fake_response(body)):
        assert len(rss_fetcher.get_feed_entries("https://feed", limit=10)) == 4


def test_published_at_is_utc_iso_or_none():
    feed = feedparser.parse(RSS)
    by_title = {e.title: e for e in feed.entries}

    assert rss_fetcher.get_published_at(by_title["new"]) == "2024-01-03T10:00:00+00:00"
    assert rss_fetcher.get_published_at(by_title["undated"]) is None


def test_image_extraction_sources():
    get = rss_fetcher.get_image_url

    assert get({"enclosures": [{"href": "https://i/a.jpg", "type": "image/jpeg"}]}) == "https://i/a.jpg"
    # audio enclosures are ignored
    assert get({"enclosures": [{"href": "https://i/a.mp3", "type": "audio/mpeg"}]}) is None
    assert get({"media_content": [{"url": "https://i/m.jpg"}]}) == "https://i/m.jpg"
    assert get({"media_thumbnail": [{"url": "https://i/t.jpg"}]}) == "https://i/t.jpg"
    assert get({"fullimage": "https://i/f.jpg"}) == "https://i/f.jpg"
    assert get({"content": [{"value": '<p><img src="https://i/c.jpg"></p>'}]}) == "https://i/c.jpg"
    assert get({}) is None
