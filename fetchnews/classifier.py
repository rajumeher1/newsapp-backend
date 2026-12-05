# fetchnews/classifier.py

from fetchnews.models import ZeroShotClassifier

# Keep in sync with the category images in the frontend (public/images/*.png)
# and with CATEGORY_ORDER in frontend src/lib/articles.js.
CATEGORY_LABELS = [
    "India",
    "World",
    "Business",
    "Sports",
    "Entertainment",
    "Finance",
    "Technology",
    "Politics",
    "Health & Fitness",
    "Science",
    "Education"
]

FALLBACK_CATEGORY = "Misc"
SCORE_THRESHOLD = 0.7


def classifier(text: str) -> list[str]:
    """Return every category whose zero-shot score is above the threshold."""

    # singleton pipeline (loaded once per runtime)
    classifier_model = ZeroShotClassifier.get()

    result = classifier_model(
        f"News article: {text}",
        candidate_labels=CATEGORY_LABELS,
        multi_label=True
    )

    categories = [
        label
        for label, score in zip(result["labels"], result["scores"])
        if score > SCORE_THRESHOLD
    ]

    return categories or [FALLBACK_CATEGORY]
