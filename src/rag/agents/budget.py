from __future__ import annotations

import asyncio
import time

from rag.config import Settings
from rag.domain.models import TokenUsage


class RunBudget:
    def __init__(self, settings: Settings, deadline_seconds: float | None = None) -> None:
        self.max_retrieval_rounds = settings.max_retrieval_rounds
        self.max_tool_calls = settings.max_tool_calls
        self.max_agent_steps = settings.max_agent_steps
        self.max_subquestions = settings.max_subquestions
        self.max_concurrent_tools = settings.max_concurrent_tools
        self.deadline_wall = time.time() + (deadline_seconds or settings.query_deadline_seconds)
        self.retrieval_rounds = 0
        self.tool_calls = 0
        self.steps = 0
        self.token_usage = TokenUsage()
        self._lock = asyncio.Lock()

    def remaining_seconds(self) -> float:
        return self.deadline_wall - time.time()

    def expired(self) -> bool:
        return self.remaining_seconds() <= 0

    async def reserve_step(self) -> bool:
        async with self._lock:
            if self.steps >= self.max_agent_steps or self.expired():
                return False
            self.steps += 1
            return True

    async def reserve_tool_call(self) -> bool:
        async with self._lock:
            if self.tool_calls >= self.max_tool_calls or self.expired():
                return False
            self.tool_calls += 1
            return True

    async def reserve_retrieval_round(self) -> bool:
        async with self._lock:
            if self.retrieval_rounds >= self.max_retrieval_rounds or self.expired():
                return False
            self.retrieval_rounds += 1
            return True

    async def add_usage(self, usage: TokenUsage) -> None:
        async with self._lock:
            self.token_usage = self.token_usage.add(usage)
