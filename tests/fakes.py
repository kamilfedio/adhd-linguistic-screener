import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import cast

import numpy as np

from adhd_screener.app.bootstrap import Services, build
from adhd_screener.config import AdaptersConfig, Config
from adhd_screener.contracts import CardStatus, Flashcard, Provenance
from adhd_screener.llm import LLM, CompletionError


def deterministic_embedding(text: str, dimensions: int = 8) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    values = [(digest[idx] / 127.5) - 1.0 for idx in range(dimensions)]
    norm = math.sqrt(sum(value * value for value in values))
    return [value / norm for value in values]


class HashEmbedder:
    """A deterministic `Embedder`: each token adds a signed unit at a hashed index.

    Texts that share tokens are close; a text with no token gets the first axis.
    `query` changes nothing (the model has no query prompt).
    """

    def __init__(self, dim: int = 32) -> None:
        self._dim = dim

    @property
    def model_id(self) -> str:
        return "hash@1"

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: Sequence[str], *, query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self._dim))
        for row, text in enumerate(texts):
            for token in re.findall(r"\w+", text.lower()):
                digest = hashlib.sha256(token.encode()).digest()
                out[row, digest[0] % self._dim] += 1.0 if digest[1] % 2 else -1.0
            if not out[row].any():
                out[row, 0] = 1.0
        return out / np.linalg.norm(out, axis=1, keepdims=True)


class ScriptedLLM:
    """The one fake LLM for tests: answers by system prompt, never calls a model.

    `script` maps a system prompt to a reply: a string is returned as is, an
    exception is raised, anything else is returned as fenced JSON. Prompts not in
    the script get `default`; with no default they raise `KeyError`, so a gap in
    the script fails the test. The first `fail_first` calls raise CompletionError.
    """

    def __init__(
        self,
        script: Mapping[str, object] | None = None,
        *,
        default: object = None,
        fail_first: int = 0,
    ) -> None:
        self.script = dict(script or {})
        self.default = default
        self.fail_first = fail_first
        self.calls: list[dict[str, object]] = []

    @property
    def ask_count(self) -> int:
        return len(self.calls)

    @property
    def system_prompts(self) -> list[str | None]:
        return [cast(str | None, c["system_prompt"]) for c in self.calls]

    @property
    def disable_thinking_flags(self) -> list[bool]:
        return [bool(c["disable_thinking"]) for c in self.calls]

    def ask(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        model: str | None = None,
        max_completion_tokens: int | None = None,
        disable_thinking: bool = True,
    ) -> str:
        self.calls.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "max_completion_tokens": max_completion_tokens,
                "disable_thinking": disable_thinking,
            }
        )
        if self.ask_count <= self.fail_first:
            raise CompletionError("scripted failure")
        reply = self.script.get(system_prompt or "", self.default)
        if reply is None:
            # Not a CompletionError: the pipeline swallows those and a missing
            # script line would silently give 0 cards.
            raise KeyError(f"no scripted reply for system prompt {system_prompt!r:.60}")
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            reply = reply(prompt)
        if isinstance(reply, str):
            return reply
        return f"```json\n{json.dumps(reply, ensure_ascii=False)}\n```"


def make_services(llm: LLM | None = None) -> Services:
    """Services on a tmp SQLite file, plain-text ingestion, a fake LLM and the
    hash embedder."""
    config = Config(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        adapters=AdaptersConfig(ingestor="plain_text"),
    )
    return build(config, llm=llm or ScriptedLLM(), embedder=HashEmbedder())


def contract_card(
    card_id: str,
    *,
    status: CardStatus = "proposed",
    measure: str = "",
    description: str = "",
) -> Flashcard:
    return Flashcard(
        id=card_id,
        status=status,
        feature="zjawisko",
        measure=measure or f"miara {card_id}",
        direction="more",
        population="adult",
        description=description or f"opis {card_id}",
        quotes=("źródło",),
        provenance=Provenance(extractor="test", model="fake", prompt_hash=""),
    )


class FakeAnonymiser:
    name = "fake@1"

    def __init__(self, names: Iterable[str], *, miss_first: int = 0) -> None:
        self.names, self.miss_first, self.calls = tuple(names), miss_first, 0

    def anonymise(self, text: str) -> str:
        self.calls += 1
        if self.calls <= self.miss_first:
            return text
        for name in self.names:
            text = text.replace(name, "[OSOBA]")
        return text
