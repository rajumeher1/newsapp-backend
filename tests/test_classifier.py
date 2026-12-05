from unittest import mock

from fetchnews import classifier as clf


def run_with_scores(labels, scores):
    fake_pipeline = mock.Mock(return_value={"labels": labels, "scores": scores})
    with mock.patch.object(clf.ZeroShotClassifier, "get", return_value=fake_pipeline):
        return clf.classifier("some text")


def test_keeps_only_labels_above_threshold():
    assert run_with_scores(["Sports", "World", "Science"], [0.95, 0.71, 0.3]) == ["Sports", "World"]


def test_falls_back_to_misc():
    assert run_with_scores(["Sports", "World"], [0.5, 0.2]) == ["Misc"]
