import time
from typing import Any

from loguru import logger
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from adhd_screener.llm import CompletionError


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
        # One record per call (time, tokens, why it stopped), read by the eval tools.
        self.timings: list[dict[str, Any]] = []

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
        logger.debug("Asking LLM: prompt_chars={}", len(prompt))

        messages: list[ChatCompletionMessageParam] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        return self._ask(
            messages, temperature, model, max_completion_tokens, disable_thinking
        )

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

        start = time.perf_counter()
        response = self._client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
            extra_body=self.disable_thinking if disable_thinking else None,
        )
        content = response.choices[0].message.content
        usage = response.usage
        self.timings.append(
            {
                "system": str(messages[0].get("content") or "")[:60],
                "thinking": not disable_thinking,
                "seconds": round(time.perf_counter() - start, 2),
                "prompt_tokens": usage.prompt_tokens if usage else None,
                "completion_tokens": usage.completion_tokens if usage else None,
                "finish_reason": response.choices[0].finish_reason,
            }
        )
        logger.debug(
            "LLM response: model={} messages={} prompt_chars={} response_chars={}",
            model,
            len(messages),
            sum(len(str(m.get("content") or "")) for m in messages),
            len(content or ""),
        )
        if content is None:
            logger.error("LLM response did not contain text content")
            raise CompletionError("LLM response did not contain text content")
        return content


__all__ = ["CompletionError", "LLMClient"]
