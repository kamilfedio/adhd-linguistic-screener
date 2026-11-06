import json
from pathlib import Path

import numpy as np
import pytest

from adhd_screener.examples import ExampleStore, sentences

pytestmark = pytest.mark.unit


class FakeEmbedder:
    def embed(self, text: str | list[str], query: bool = False) -> np.ndarray:
        texts = [text] if isinstance(text, str) else text
        out = np.zeros((len(texts), 3))
        for i, t in enumerate(texts):
            out[i] = [len(t) % 7 + 1, t.count(",") + 1, len(t.split())]
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        return out if not isinstance(text, str) else out[0]


def write_examples(path: Path) -> Path:
    rows = [
        {
            "id": "R-1-present",
            "label": "present",
            "measure": "repetitions",
            "text": "Szuka, szuka wszędzie dookoła. Potem idzie spać do domu.",
        },
        {
            "id": "R-1-absent",
            "label": "absent",
            "measure": "repetitions",
            "text": "Szuka wszędzie dookoła domu. Potem idzie spać do łóżka.",
        },
    ]
    file = path / "examples.jsonl"
    file.write_text("\n".join(json.dumps(r) for r in rows))
    return file


def test_sentences_drop_fragments_shorter_than_four_words() -> None:
    assert sentences("Tak. Ala ma kota i psa. Nie!") == ["Ala ma kota i psa."]


def test_nearest_filters_by_label_and_candidates(tmp_path: Path) -> None:
    store = ExampleStore(None, FakeEmbedder())
    assert store.index(write_examples(tmp_path)) == 4
    present = store.nearest("Szuka, szuka wszędzie.", "present")
    assert [t for t, _ in present] == ["Szuka, szuka wszędzie dookoła."]
    assert store.nearest("Szuka, szuka wszędzie.", "absent") == []
    everything = store.nearest("Szuka wszędzie.", "absent", with_candidates=False)
    assert len(everything) == 2
