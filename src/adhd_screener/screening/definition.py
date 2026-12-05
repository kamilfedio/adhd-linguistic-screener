import hashlib
import json

from adhd_screener.screening import metrics, norm, tokens, wordlists
from adhd_screener.screening.metrics import Registry

POLEMO_DEFINITION_HASH = "b887ab8e8f12f03e"


class NormMismatchError(ValueError):
    """The measure definitions differ from the ones the norm was built with."""


def registry_hash(registry: Registry) -> str:
    specs = [
        [key, s.version, s.phenomenon, s.context_only, s.judged, s.count is not None]
        for key, s in sorted(registry.items())
    ]
    payload = {
        "specs": specs,
        "norm_words": [metrics.NORM_MIN_WORDS, metrics.NORM_MAX_WORDS],
        "repeat_min": norm.REPEAT_MIN,
        "tokens": tokens.TOKENS_VERSION,
        "wordlists": wordlists.WORDLISTS_VERSION,
    }
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()[:16]


def expected_hash(reference: norm.Norm) -> str:
    return reference.definition_hash or POLEMO_DEFINITION_HASH
