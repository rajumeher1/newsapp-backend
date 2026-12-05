from unittest import mock

from cron import main


def entry(link):
    return {"link": link, "title": f"title {link}"}


def test_collect_candidates_dedupes_links_across_feeds():
    feeds = {"A": "urlA", "B": "urlB"}
    results = {"urlA": [entry("1"), entry("2")], "urlB": [entry("2"), entry("3")]}

    with mock.patch.object(main, "RSS_FEEDS", feeds), \
         mock.patch.object(main, "get_feed_entries", side_effect=lambda u: results[u]):
        candidates = main.collect_candidates()

    assert [(s, e["link"]) for s, e in candidates] == [("A", "1"), ("A", "2"), ("B", "3")]


def test_run_fails_when_nothing_can_be_fetched():
    with mock.patch.object(main, "collect_candidates", return_value=[]):
        assert main.run() == 1


def test_run_processes_only_new_links_and_survives_errors():
    candidates = [("A", entry("old")), ("A", entry("ok")), ("B", entry("skip")), ("B", entry("boom"))]

    def fake_process(item, source):
        if item["link"] == "boom":
            raise ValueError("model exploded")
        if item["link"] == "skip":
            return None
        return {"link": item["link"], "title": "t"}

    with mock.patch.object(main, "collect_candidates", return_value=candidates), \
         mock.patch.object(main.db, "get_existing_links", return_value={"old"}), \
         mock.patch.object(main, "process_item", side_effect=fake_process) as process, \
         mock.patch.object(main.db, "save_article", return_value=True) as save, \
         mock.patch.object(main.db, "delete_old_articles", return_value=2) as cleanup, \
         mock.patch.object(main.db, "count_articles", return_value=10):
        assert main.run() == 0

    processed = [c.args[0]["link"] for c in process.call_args_list]
    assert processed == ["ok", "skip", "boom"]          # "old" was never processed
    save.assert_called_once_with({"link": "ok", "title": "t"})
    cleanup.assert_called_once()
