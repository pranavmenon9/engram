"""Thin wrapper around Groq's chat API.

Why a wrapper: the rest of the code only calls `complete(system, user)`, so tests
can pass a fake and later phases can swap models or providers in one place.
"""
from functools import lru_cache

from app.config import get_settings


class GroqLLM:
    def __init__(self, api_key: str, model: str):
        from groq import Groq

        if not api_key:
            raise RuntimeError("GROQ_API_KEY is empty - add it to .env")
        self.client = Groq(api_key=api_key)
        self.model = model
        self.prompt_tokens = self.completion_tokens = self.calls = 0  # running totals, used by the evaluation

    def complete(self, system: str, user: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0,  # factual Q&A: we want the same answer every time
            reasoning_effort="low",  # gpt-oss models 'think' first; low keeps latency and tokens small
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        self.calls += 1
        if resp.usage:
            self.prompt_tokens += resp.usage.prompt_tokens
            self.completion_tokens += resp.usage.completion_tokens
        return resp.choices[0].message.content or ""


@lru_cache
def get_llm_for(size: str) -> GroqLLM:
    """'small' or 'large' model (both on Groq, names come from settings)."""
    s = get_settings()
    return GroqLLM(s.groq_api_key, s.groq_model_small if size == "small" else s.groq_model_large)


def get_llm() -> GroqLLM:
    return get_llm_for(get_settings().answer_model)
