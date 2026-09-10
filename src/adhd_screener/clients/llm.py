from dataclasses import dataclass, field
from typing import Any, Literal

from loguru import logger
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

Role = Literal["system", "user", "assistant"]


@dataclass
class Message:
    content: str
    role: Role

    def to_message_param(self) -> ChatCompletionMessageParam:
        match self.role:
            case "system":
                return {"role": "system", "content": self.content}
            case "user":
                return {"role": "user", "content": self.content}
            case "assistant":
                return {"role": "assistant", "content": self.content}


class CompletionError(Exception):
    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


@dataclass
class ChatHistory:
    history: dict[str, list[Message]] = field(default_factory=dict)

    def add_message(self, session_id: str, content: str, role: Role) -> None:
        self.get_history(session_id).append(Message(content=content, role=role))

    def get_history(self, session_id: str) -> list[Message]:
        return self.history.setdefault(session_id, [])

    def get_messages(self, session_id: str) -> list[ChatCompletionMessageParam]:
        return [message.to_message_param() for message in self.get_history(session_id)]


class LLMClient:
    disable_thinking: dict[str, Any] = {
        "chat_template_kwargs": {
            "enable_thinking": False,
        }
    }

    def __init__(
        self,
        url: str = "http://127.0.0.1:8080/",
        api_key: str = "not-needed",
        model: str = "mlx-community/gemma-4-e4b-it-4bit",
        max_completion_tokens: int = 4096,
    ) -> None:
        self._client = OpenAI(base_url=url, api_key=api_key)
        self._model = model
        self._max_completion_tokens = max_completion_tokens

        self._chat_history = ChatHistory()

        logger.debug(f"LLMClient initialized with model={model}")

    def ask(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        model: str | None = None,
        max_completion_tokens: int | None = None,
        disable_thinking: bool = True,
    ) -> str:
        logger.debug("Asking LLM")

        messages: list[ChatCompletionMessageParam] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        return self._ask(
            messages, temperature, model, max_completion_tokens, disable_thinking
        )

    def chat(
        self,
        prompt: str,
        session_id: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        model: str | None = None,
        max_completion_tokens: int | None = None,
        disable_thinking: bool = True,
    ) -> str:
        logger.debug(f"Chatting with LLM: prompt={prompt} session_id={session_id}")

        history = self._chat_history.get_history(session_id)
        if not history and system_prompt:
            self._chat_history.add_message(session_id, system_prompt, "system")

        self._chat_history.add_message(session_id, prompt, "user")

        messages = self._chat_history.get_messages(session_id)

        content = self._ask(
            messages, temperature, model, max_completion_tokens, disable_thinking
        )

        self._chat_history.add_message(session_id, content, "assistant")
        return content

    def _ask(
        self,
        messages: list[ChatCompletionMessageParam],
        temperature: float = 0.0,
        model: str | None = None,
        max_completion_tokens: int | None = None,
        disable_thinking: bool = True,
    ) -> str:
        if max_completion_tokens is None:
            max_completion_tokens = self._max_completion_tokens

        if model is None:
            model = self._model

        response = self._client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
            extra_body=self.disable_thinking if disable_thinking else None,
        )
        logger.debug(response)

        content = response.choices[0].message.content
        if content is None:
            logger.error("LLM response did not contain text content")
            raise CompletionError("LLM response did not contain text content")
        return content


if __name__ == "__main__":
    from argparse import ArgumentParser
    from uuid import uuid4

    from adhd_screener.config import Config

    config = Config()

    parser = ArgumentParser("LLM client")
    parser.add_argument("--prompt", type=str, help="")
    parser.add_argument("--system_prompt", type=str, help="")
    parser.add_argument("--temperature", type=float, default=0.0, help="")
    parser.add_argument("--model", type=str, help="", default=config.open_ai.model)
    parser.add_argument(
        "--api-key",
        type=str,
        help="",
        default=config.open_ai.api_key.get_secret_value(),
    )
    parser.add_argument("--ask-mode", action="store_true")

    args = parser.parse_args()

    llm = LLMClient(api_key=args.api_key, model=args.model)

    if args.ask_mode:
        if not args.prompt:
            parser.error("prompt is required in ask mode")

        result = llm.ask(
            prompt=args.prompt,
            system_prompt=args.system_prompt,
            temperature=args.temperature,
        )
        logger.info(result)
    else:
        session_id = str(uuid4())

        msg = input("Enter your message: ")
        while msg != "/bye":
            result = llm.chat(
                prompt=msg,
                session_id=session_id,
                system_prompt=args.system_prompt,
                temperature=args.temperature,
            )
            logger.info(result)

            msg = input("Enter your message: ")
