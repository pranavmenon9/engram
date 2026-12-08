"""A Groq client that respects the free tier's 8,000 tokens/minute limit.

Why: the evaluation makes hundreds of LLM calls. Instead of hitting 429 errors and
retrying blindly, we keep a rolling one-minute count of tokens used and wait when the next
call would go over. Real usage from each response replaces our estimate.
"""
import json
import re
import time
from collections import deque

from groq import APIConnectionError, APIStatusError, Groq, RateLimitError

from app.config import get_settings


class DailyLimitReached(Exception):
    """Groq's per-day token/request allowance is used up; resume later."""


class RateLimitedLLM:
    def __init__(self, model: str | None = None, tokens_per_minute: int = 6500):
        s = get_settings()
        self.client = Groq(api_key=s.groq_api_key, max_retries=0, timeout=90.0)
        self.model = model or s.groq_model_large
        self.budget = tokens_per_minute
        self.window: deque[list] = deque()  # [timestamp, tokens]
        self.calls = self.prompt_tokens = self.completion_tokens = 0

    def _used(self) -> int:
        now = time.time()
        while self.window and now - self.window[0][0] > 60:
            self.window.popleft()
        return sum(t for _, t in self.window)

    def _wait_for(self, estimate: int) -> None:
        while self._used() + estimate > self.budget and self.window:
            time.sleep(max(1.0, 61 - (time.time() - self.window[0][0])))

    def complete(self, system: str, user: str, max_tokens: int = 1200) -> str:
        estimate = int(len(system + user) / 3.2) + 600
        for attempt in range(8):
            self._wait_for(estimate)
            entry = [time.time(), estimate]
            self.window.append(entry)
            try:
                r = self.client.chat.completions.create(
                    model=self.model, temperature=0, max_tokens=max_tokens,
                    reasoning_effort="low",
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}])
            except RateLimitError as e:
                msg = str(e).lower()
                if "per day" in msg or "tokens per day" in msg or "tpd" in msg:
                    raise DailyLimitReached(str(e)) from e
                time.sleep(15 * (attempt + 1))
                continue
            except APIConnectionError:  # includes timeouts and brief internet drops
                time.sleep(10 * (attempt + 1))
                continue
            except APIStatusError as e:
                if e.status_code >= 500:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise
            u = r.usage
            entry[1] = u.total_tokens
            self.calls += 1
            self.prompt_tokens += u.prompt_tokens
            self.completion_tokens += u.completion_tokens
            return r.choices[0].message.content or ""
        raise RuntimeError("Groq kept failing after 8 attempts")

    def complete_json(self, system: str, user: str, max_tokens: int = 1200) -> dict | None:
        """Ask for JSON and parse leniently (models sometimes wrap it in text)."""
        text = self.complete(system, user, max_tokens)
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
