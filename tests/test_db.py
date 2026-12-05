from unittest import mock

import pytest

from fetchnews import db


@pytest.fixture
def client():
    fake = mock.MagicMock()
    with mock.patch.object(db, "get_client", return_value=fake):
        yield fake


def table(client):
    return client.table.return_value


def test_get_client_requires_credentials(monkeypatch):
    db.get_client.cache_clear()
    monkeypatch.setattr(db.config, "SUPABASE_URL", None)
    monkeypatch.setattr(db.config, "SUPABASE_SERVICE_KEY", None)
    with pytest.raises(RuntimeError, match="SUPABASE_URL"):
        db.get_client()
    db.get_client.cache_clear()


def test_get_existing_links_chunks_requests(client):
    links = [f"https://example.com/{i}" for i in range(25)]
    in_query = table(client).select.return_value.in_.return_value
    in_query.execute.return_value.data = [{"link": links[0]}]

    found = db.get_existing_links(links + [None, ""])

    # 25 unique links, 10 per request -> 3 requests
    assert table(client).select.return_value.in_.call_count == 3
    assert found == {links[0]}


def test_get_existing_links_empty_makes_no_request(client):
    assert db.get_existing_links([]) == set()
    client.table.assert_not_called()


def test_find_similar_article_returns_best_match(client):
    row = {"id": "abc", "title": "Same story", "similarity": 0.93}
    client.rpc.return_value.execute.return_value.data = [row]

    result = db.find_similar_article([0.1, 0.2], threshold=0.85, use_title=True)

    assert result == row
    name, params = client.rpc.call_args.args
    assert name == "match_similar_articles"
    assert params["query_embedding"] == [0.1, 0.2]
    assert params["similarity_threshold"] == 0.85
    assert params["use_title"] is True
    assert params["lookback_days"] == db.config.DEDUP_LOOKBACK_DAYS


def test_find_similar_article_none_when_no_rows(client):
    client.rpc.return_value.execute.return_value.data = []
    assert db.find_similar_article([0.1], threshold=0.85) is None


def test_save_article_ignores_duplicate_links(client):
    upsert = table(client).upsert
    upsert.return_value.execute.return_value.data = [{"id": "1"}]
    assert db.save_article({"link": "x"}) is True

    upsert.return_value.execute.return_value.data = []  # conflict -> nothing inserted
    assert db.save_article({"link": "x"}) is False

    assert upsert.call_args.kwargs == {"on_conflict": "link", "ignore_duplicates": True}


def test_delete_old_articles_uses_cutoff(client):
    delete = table(client).delete
    delete.return_value.lt.return_value.execute.return_value.count = 4

    assert db.delete_old_articles(days=30) == 4

    column, cutoff = delete.return_value.lt.call_args.args
    assert column == "created_at"
    assert "T" in cutoff  # ISO timestamp
