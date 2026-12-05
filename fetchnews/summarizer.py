# fetchnews/summarizer.py

from __future__ import annotations

import logging
from typing import Optional

import requests
import torch
import trafilatura

from fetchnews.config import HEADERS, REQUEST_TIMEOUT
from fetchnews.models import Summarizer

logger = logging.getLogger(__name__)


def summarizer(url: str) -> Optional[str]:
    """
    Download the article at `url`, extract its text and summarize it.
    Returns None if the page can't be fetched or has no readable content.
    """
    try:
        response = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()

        content = trafilatura.extract(response.text)

        if not content:
            logger.info("No extractable content at %s", url)
            return None

        tokenizer, model, device = Summarizer.get()

        inputs = tokenizer(
            content,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
            padding="longest"
        ).to(device)

        with torch.no_grad():

            summary_ids = model.generate(
                inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=110,
                min_length=60,
                num_beams=1,
                do_sample=False
            )

        summary = tokenizer.decode(
            summary_ids[0],
            skip_special_tokens=True
        ).strip()

        return summary or None

    except Exception as exc:  # noqa: BLE001 - one bad article must not stop the run
        logger.error("Error fetching/summarizing %s: %s", url, exc)
        return None
