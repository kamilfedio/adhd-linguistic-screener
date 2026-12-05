from typing import Literal, Protocol

from adhd_screener.contracts import Transcript


class Anonymiser(Protocol):
    name: str

    def anonymise(self, text: str) -> str: ...


class SessionStore(Protocol):
    def add_turn(
        self, session_id: str, role: Literal["patient", "assistant"], text: str
    ) -> None: ...

    def transcript(self, session_id: str) -> Transcript: ...

    def replace_turn(self, session_id: str, index: int, text: str) -> None: ...

    def close(self, session_id: str) -> None: ...
