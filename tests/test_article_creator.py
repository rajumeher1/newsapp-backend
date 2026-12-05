from unittest import mock

import pytest

from fetchnews import article_creator as ac

ITEM = {
    "title": "  Big story  ",
    "link": "https://x/story",
    "published_parsed": None,
}


@pytest.fixture
def pipeline():
    """Mock every expensive step so only the control flow is under test."""
    with mock.patch.object(ac, "create_embedding", side_effect=lambda t: [float(len(t))]) as emb, \
         mock.patch.object(ac.db, "find_similar_article", return_value=None) as sim, \
         mock.patch.object(ac, "summarizer", return_value="A short summary.") as summ, \
         mock.patch.object(ac, "classifier", return_value=["World"]) as cls:
        yield mock.Mock(embedding=emb, similar=sim, summarizer=summ, classifier=cls)


def test_builds_article_for_new_story(pipeline):
    article = ac.process_item(ITEM, "Some Source")

    assert article["title"] == "Big story"          # stripped
    assert article["summary"] == "A short summary."
    assert article["link"] == "https://x/story"
    assert article["source"] == "Some Source"
    assert article["category"] == ["World"]
    assert article["image"] is None
    assert article["published_at"] is None
    assert article["title_embedding"] == [float(len("Big story"))]
    assert article["embedding"] == [float(len("Big story. A short summary."))]
    # two duplicate checks: title first, then full text
    assert [c.kwargs["use_title"] for c in pipeline.similar.call_args_list] == [True, False]


@pytest.mark.parametrize("item", [{}, {"title": "no link"}, {"link": "https://x"}, {"title": " ", "link": "https://x"}])
def test_skips_items_missing_title_or_link(pipeline, item):
    assert ac.process_item(item, "S") is None
    pipeline.summarizer.assert_not_called()


def test_similar_title_skips_before_expensive_work(pipeline):
    pipeline.similar.return_value = {"id": "1", "title": "Same", "similarity": 0.9}

    assert ac.process_item(ITEM, "S") is None
    pipeline.summarizer.assert_not_called()
    pipeline.classifier.assert_not_called()


def test_skips_when_summary_unavailable(pipeline):
    pipeline.summarizer.return_value = None

    assert ac.process_item(ITEM, "S") is None
    pipeline.classifier.assert_not_called()


def test_similar_content_is_skipped(pipeline):
    pipeline.similar.side_effect = [None, {"id": "1", "title": "Same", "similarity": 0.9}]

    assert ac.process_item(ITEM, "S") is None
