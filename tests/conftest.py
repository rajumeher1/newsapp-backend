"""
Test setup.

The real ML libraries (torch, transformers, sentence-transformers) are huge and
the models can't be downloaded in CI-style unit tests, so when they aren't
installed they're replaced with stubs. The tests below cover everything
*around* the models (DB layer, RSS parsing, pipeline control flow); the models
themselves are always mocked.
"""

import sys
from unittest import mock

for _name in ("torch", "transformers", "sentence_transformers"):
    try:
        __import__(_name)
    except ImportError:
        sys.modules[_name] = mock.MagicMock()
