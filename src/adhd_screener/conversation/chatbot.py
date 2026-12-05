import re

from adhd_screener.llm import LLM

from .ports import Anonymiser, SessionStore

ROLES = {"patient": "Pacjent", "assistant": "Asystent"}
ROLE_PREFIX = re.compile(
    r"^\s*(?:(?:Asystent|Pacjent|\[OSOBA\])\s*:\s*)+", re.IGNORECASE
)


def _line(role: str, text: str) -> str:
    return f"{role}: {re.sub(r'\s*[\r\n]\s*', ' ', text)}"


class Chatbot:
    def __init__(
        self,
        llm: LLM,
        anonymiser: Anonymiser,
        sessions: SessionStore,
        prompt: str,
        disable_thinking: bool = False,
    ) -> None:
        self.llm, self.anonymiser, self.sessions = llm, anonymiser, sessions
        self.prompt, self.disable_thinking = prompt, disable_thinking

    def reply(self, session_id: str, raw: str) -> str:
        text = self.anonymiser.anonymise(raw)
        turns = self.sessions.transcript(session_id).turns
        lines = [_line(ROLES[t.role], t.text) for t in turns]
        prompt = "\n".join([*lines, _line(ROLES["patient"], text)])
        answer = self.llm.ask(
            prompt,
            system_prompt=self.prompt,
            disable_thinking=self.disable_thinking,
        )
        answer = self.anonymiser.anonymise(ROLE_PREFIX.sub("", answer))
        # Stored only after the answer: a failed call leaves no orphan turn.
        self.sessions.add_turn(session_id, "patient", text)
        self.sessions.add_turn(session_id, "assistant", answer)
        return answer

    def close(self, session_id: str) -> None:
        self.sessions.close(session_id)
        for turn in self.sessions.transcript(session_id).turns:
            text = self.anonymiser.anonymise(turn.text)
            if text != turn.text:
                self.sessions.replace_turn(session_id, turn.index, text)
