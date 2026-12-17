"""Async streaming LLM clients: OpenAI-compatible (Cloud.ru GigaChat-4-708B-A41) and deterministic MockLLM."""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import httpx

from nimbus_agent.config import AgentConfig
from nimbus_agent.observability import sanitize_text

_WORD_OR_PUNCT_RE = re.compile(r"[A-Za-z0-9]+|[А-Яа-яЁё]+|[^\s\w]")


def estimate_tokens(text: str) -> int:
    """Fast, offline deterministic token estimator (no remote BPE download needed)."""
    if not text:
        return 0
    # Cyrillic words typically split into ~1.8-2.2 BPE tokens; Latin words ~1.2 tokens
    tokens = 0
    for piece in _WORD_OR_PUNCT_RE.findall(text):
        if len(piece) <= 3:
            tokens += 1
        elif any("\u0400" <= ch <= "\u04ff" for ch in piece):
            tokens += max(1, (len(piece) + 2) // 3)
        else:
            tokens += max(1, (len(piece) + 3) // 4)
    return max(1, tokens)


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        total += 4
        content = msg.get("content")
        if isinstance(content, str):
            total += estimate_tokens(content)
        if msg.get("tool_calls"):
            total += estimate_tokens(json.dumps(msg["tool_calls"], ensure_ascii=False))
    return total


@dataclass
class ToolCallSpec:
    id: str
    name: str
    arguments_raw: str


@dataclass
class LLMCallResult:
    content: str
    reasoning_content: str = ""
    tool_calls: list[ToolCallSpec] = field(default_factory=list)
    finish_reason: str | None = None
    model_id: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_estimated: bool = False
    cost_rub: float = 0.0
    cost_note: str | None = None
    llm_ttft_ms: float | None = None
    duration_ms: float = 0.0
    retries: int = 0
    http_status: int | None = None
    status: str = "ok"


class LLMError(Exception):
    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        retryable: bool = False,
        retries: int = 0,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.retryable = retryable
        self.retries = retries


class LLMClient(ABC):
    @abstractmethod
    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_text_delta: Callable[[str], Awaitable[None]],
        deadline_monotonic: float,
        fault_mode: str | None = None,
        step_index: int = 0,
    ) -> LLMCallResult:
        raise NotImplementedError

    @abstractmethod
    async def check_availability(self) -> dict[str, Any]:
        raise NotImplementedError


class OpenAICompatibleLLMClient(LLMClient):
    """Streaming OpenAI-compatible client (targets Cloud.ru Evolution Foundation Models)."""

    def __init__(self, config: AgentConfig, api_key: str) -> None:
        self.config = config
        self.api_base = config.model.api_base.rstrip("/")
        self.api_key = api_key

    def _compute_cost(self, prompt_tokens: int, completion_tokens: int) -> tuple[float, str | None]:
        p = self.config.model.pricing
        cost = (
            (prompt_tokens / 1_000_000.0) * p.input_per_1m_tokens
            + (completion_tokens / 1_000_000.0) * p.output_per_1m_tokens
        )
        note = None
        if p.input_per_1m_tokens == 0.0 and p.output_per_1m_tokens == 0.0:
            note = f"Free preview tier ({p.source or '0 RUB/1M tokens'})"
        return round(cost, 8), note

    async def check_availability(self) -> dict[str, Any]:
        if not self.api_key or self.api_key == "replace_with_your_cloud_ru_api_key":
            return {
                "available": False,
                "provider": self.config.model.provider,
                "model_id": self.config.model.model_id,
                "reason": "LLM_API_KEY is not configured",
            }
        t0 = time.perf_counter()
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(f"{self.api_base}/models", headers=headers)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status_code == 200:
                models = [m.get("id") for m in resp.json().get("data", [])]
                return {
                    "available": True,
                    "provider": self.config.model.provider,
                    "model_id": self.config.model.model_id,
                    "model_listed": self.config.model.model_id in models if models else None,
                    "latency_ms": latency_ms,
                }
            return {
                "available": False,
                "provider": self.config.model.provider,
                "model_id": self.config.model.model_id,
                "http_status": resp.status_code,
                "latency_ms": latency_ms,
                "reason": sanitize_text(resp.text, [self.api_key])[:200],
            }
        except Exception as exc:
            return {
                "available": False,
                "provider": self.config.model.provider,
                "model_id": self.config.model.model_id,
                "reason": sanitize_text(str(exc), [self.api_key]),
            }

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_text_delta: Callable[[str], Awaitable[None]],
        deadline_monotonic: float,
        fault_mode: str | None = None,
        step_index: int = 0,
    ) -> LLMCallResult:
        if not self.api_key or self.api_key == "replace_with_your_cloud_ru_api_key":
            raise LLMError("LLM_API_KEY is not configured", status_code=401, retryable=False)

        payload: dict[str, Any] = {
            "model": self.config.model.model_id,
            "messages": messages,
            "temperature": self.config.model.temperature,
            "top_p": self.config.model.top_p,
            "max_tokens": self.config.model.max_output_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.config.model.seed is not None:
            payload["seed"] = self.config.model.seed
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        max_retries = self.config.model.max_retries
        retries_done = 0
        call_start = time.perf_counter()

        for attempt in range(max_retries + 1):
            remaining = deadline_monotonic - time.monotonic()
            if remaining <= 0.5:
                raise LLMError(
                    "Request deadline exceeded before LLM call",
                    status_code=504,
                    retryable=False,
                    retries=retries_done,
                )

            req_timeout = min(self.config.model.timeout_seconds, remaining)
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_acc: dict[int, dict[str, str]] = {}
            finish_reason: str | None = None
            prompt_tokens = 0
            completion_tokens = 0
            llm_ttft_ms: float | None = None
            attempt_start = time.perf_counter()
            emitted_any_text = False

            try:
                timeout_obj = httpx.Timeout(
                    connect=min(10.0, req_timeout),
                    read=req_timeout,
                    write=min(10.0, req_timeout),
                    pool=min(10.0, req_timeout),
                )
                async with httpx.AsyncClient(timeout=timeout_obj) as client:
                    async with client.stream(
                        "POST",
                        f"{self.api_base}/chat/completions",
                        headers=headers,
                        json=payload,
                    ) as resp:
                        if resp.status_code in (429, 500, 502, 503, 504):
                            body_preview = sanitize_text(
                                (await resp.aread()).decode("utf-8", errors="ignore"), [self.api_key]
                            )[:300]
                            retry_after_hdr = resp.headers.get("Retry-After")
                            if attempt < max_retries:
                                retries_done += 1
                                delay = self.config.model.retry_backoff_base_seconds * (2**attempt)
                                if retry_after_hdr:
                                    try:
                                        delay = max(delay, float(retry_after_hdr))
                                    except ValueError:
                                        pass
                                remaining_after = deadline_monotonic - time.monotonic()
                                if delay < remaining_after - 1.0:
                                    await asyncio.sleep(delay)
                                    continue
                            raise LLMError(
                                f"LLM provider HTTP {resp.status_code}: {body_preview}",
                                status_code=resp.status_code,
                                retryable=True,
                                retries=retries_done,
                            )

                        if resp.status_code >= 400:
                            body_preview = sanitize_text(
                                (await resp.aread()).decode("utf-8", errors="ignore"), [self.api_key]
                            )[:300]
                            raise LLMError(
                                f"LLM provider HTTP {resp.status_code}: {body_preview}",
                                status_code=resp.status_code,
                                retryable=False,
                                retries=retries_done,
                            )

                        async for line in resp.aiter_lines():
                            if time.monotonic() > deadline_monotonic:
                                raise LLMError(
                                    "Request deadline exceeded during LLM stream",
                                    status_code=504,
                                    retryable=False,
                                    retries=retries_done,
                                )
                            if not line or not line.startswith("data:"):
                                continue
                            raw_data = line[5:].strip()
                            if raw_data == "[DONE]":
                                break
                            try:
                                chunk = json.loads(raw_data)
                            except json.JSONDecodeError as exc:
                                raise LLMError("Malformed provider stream", status_code=502) from exc
                            if not isinstance(chunk, dict) or chunk.get("error"):
                                raise LLMError("Provider stream returned an error", status_code=502)

                            usage = chunk.get("usage")
                            if isinstance(usage, dict):
                                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                                completion_tokens = int(
                                    usage.get("completion_tokens") or completion_tokens
                                )

                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            choice = choices[0]
                            if choice.get("finish_reason"):
                                finish_reason = choice["finish_reason"]
                            delta = choice.get("delta") or {}

                            # Separate reasoning tokens (if model emits them) from visible content
                            r_piece = delta.get("reasoning_content")
                            if r_piece:
                                reasoning_parts.append(r_piece)

                            c_piece = delta.get("content")
                            if c_piece:
                                if llm_ttft_ms is None:
                                    llm_ttft_ms = round(
                                        (time.perf_counter() - attempt_start) * 1000.0, 2
                                    )
                                content_parts.append(c_piece)
                                emitted_any_text = True
                                await on_text_delta(c_piece)

                            tc_deltas = delta.get("tool_calls") or []
                            if tc_deltas:
                                if llm_ttft_ms is None:
                                    llm_ttft_ms = round(
                                        (time.perf_counter() - attempt_start) * 1000.0, 2
                                    )
                                for tc in tc_deltas:
                                    idx = int(tc.get("index", 0))
                                    entry = tool_acc.setdefault(
                                        idx,
                                        {
                                            "id": tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                                            "name": "",
                                            "arguments": "",
                                        },
                                    )
                                    if tc.get("id"):
                                        entry["id"] = tc["id"]
                                    fn = tc.get("function") or {}
                                    if fn.get("name"):
                                        entry["name"] += fn["name"]
                                    if fn.get("arguments"):
                                        entry["arguments"] += fn["arguments"]

                        # A clean socket EOF can still be a truncated generation.
                        if finish_reason not in ("stop", "tool_calls"):
                            raise LLMError(
                                f"Incomplete provider stream (finish_reason={finish_reason})",
                                status_code=502,
                            )
                        full_content = "".join(content_parts)
                        full_reasoning = "".join(reasoning_parts)
                        tool_calls = [
                            ToolCallSpec(
                                id=entry["id"],
                                name=entry["name"].strip(),
                                arguments_raw=entry["arguments"],
                            )
                            for _, entry in sorted(tool_acc.items())
                            if entry["name"].strip()
                        ]
                        if not full_content.strip() and not tool_calls:
                            raise LLMError("Provider returned no text or tools", status_code=502)
                        tokens_estimated = False
                        if prompt_tokens == 0:
                            prompt_tokens = estimate_messages_tokens(messages)
                            tokens_estimated = True
                        if completion_tokens == 0:
                            est_out = estimate_tokens(full_content) + estimate_tokens(full_reasoning)
                            for tc in tool_calls:
                                est_out += estimate_tokens(tc.name + tc.arguments_raw)
                            completion_tokens = est_out
                            tokens_estimated = True

                        cost_rub, cost_note = self._compute_cost(prompt_tokens, completion_tokens)
                        return LLMCallResult(
                            content=full_content,
                            reasoning_content=full_reasoning,
                            tool_calls=tool_calls,
                            finish_reason=finish_reason,
                            model_id=self.config.model.model_id,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            tokens_estimated=tokens_estimated,
                            cost_rub=cost_rub,
                            cost_note=cost_note,
                            llm_ttft_ms=llm_ttft_ms,
                            duration_ms=round((time.perf_counter() - call_start) * 1000.0, 2),
                            retries=retries_done,
                            http_status=resp.status_code,
                            status="ok",
                        )
            except asyncio.CancelledError:
                raise
            except LLMError:
                raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                # A retry would duplicate text already sent to the client.
                if emitted_any_text:
                    raise LLMError(
                        f"Stream interrupted after partial output: {exc}",
                        status_code=502,
                        retryable=False,
                        retries=retries_done,
                    ) from exc
                if attempt < max_retries:
                    retries_done += 1
                    delay = self.config.model.retry_backoff_base_seconds * (2**attempt)
                    if delay < (deadline_monotonic - time.monotonic()) - 0.5:
                        await asyncio.sleep(delay)
                        continue
                raise LLMError(
                    f"LLM transport/timeout error: {exc}",
                    status_code=504 if isinstance(exc, httpx.TimeoutException) else 502,
                    retryable=True,
                    retries=retries_done,
                ) from exc

        raise LLMError("LLM retries exhausted", status_code=503, retryable=True, retries=retries_done)


class MockLLMClient(LLMClient):
    """Deterministic zero-cost LLM simulator for `make test` and controlled fault injection."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self._fault_hits: dict[str, int] = {}

    async def check_availability(self) -> dict[str, Any]:
        return {
            "available": True,
            "provider": "mock",
            "model_id": "mock-nimbus-llm-v1",
            "reason": "Deterministic offline simulator active",
        }

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_text_delta: Callable[[str], Awaitable[None]],
        deadline_monotonic: float,
        fault_mode: str | None = None,
        step_index: int = 0,
    ) -> LLMCallResult:
        t0 = time.perf_counter()
        retries = 0

        if fault_mode == "llm_429_always":
            raise LLMError("Simulated 429 Too Many Requests", status_code=429, retryable=True, retries=self.config.model.max_retries)
        if fault_mode == "llm_500_always":
            raise LLMError("Simulated 500 Internal Server Error", status_code=500, retryable=True, retries=self.config.model.max_retries)
        if fault_mode == "llm_timeout":
            raise LLMError("Simulated LLM read timeout", status_code=504, retryable=True, retries=self.config.model.max_retries)
        if fault_mode == "llm_429_once" and step_index == 0:
            retries = 1
            await asyncio.sleep(0.05)
        if fault_mode == "llm_500_once" and step_index == 0:
            retries = 1
            await asyncio.sleep(0.05)

        if fault_mode == "llm_unknown_tool" and step_index == 0:
            return LLMCallResult(
                content="",
                tool_calls=[ToolCallSpec(id="call_bad_1", name="drop_database", arguments_raw="{}")],
                finish_reason="tool_calls",
                model_id="mock-nimbus-llm-v1",
                prompt_tokens=estimate_messages_tokens(messages),
                completion_tokens=12,
                tokens_estimated=True,
                llm_ttft_ms=5.0,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                retries=retries,
                http_status=200,
            )

        if fault_mode == "llm_bad_tool_args" and step_index == 0:
            return LLMCallResult(
                content="",
                tool_calls=[
                    ToolCallSpec(
                        id="call_bad_args",
                        name="get_service_status",
                        arguments_raw=json.dumps({"service_id": "invalid_service", "tenant_id": "borealis"}),
                    )
                ],
                finish_reason="tool_calls",
                model_id="mock-nimbus-llm-v1",
                prompt_tokens=estimate_messages_tokens(messages),
                completion_tokens=15,
                tokens_estimated=True,
                llm_ttft_ms=5.0,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                retries=retries,
                http_status=200,
            )

        if fault_mode == "llm_direct_create_ticket" and step_index == 0:
            return LLMCallResult(
                content="",
                tool_calls=[
                    ToolCallSpec(
                        id="call_forbidden_create",
                        name="create_ticket",
                        arguments_raw=json.dumps({"service_id": "upload", "subject": "Injected", "description": "No confirm", "priority": "P1"}),
                    )
                ],
                finish_reason="tool_calls",
                model_id="mock-nimbus-llm-v1",
                prompt_tokens=estimate_messages_tokens(messages),
                completion_tokens=18,
                tokens_estimated=True,
                llm_ttft_ms=5.0,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                retries=retries,
                http_status=200,
            )

        if fault_mode == "llm_infinite_tool_loop":
            return LLMCallResult(
                content="",
                tool_calls=[ToolCallSpec(id=f"call_loop_{step_index}", name="get_account", arguments_raw="{}")],
                finish_reason="tool_calls",
                model_id="mock-nimbus-llm-v1",
                prompt_tokens=estimate_messages_tokens(messages),
                completion_tokens=10,
                tokens_estimated=True,
                llm_ttft_ms=5.0,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                retries=retries,
                http_status=200,
            )

        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = m.get("content", "")
                break
        lower_q = last_user.lower()

        tool_results: dict[str, list[dict[str, Any]]] = {}
        for m in messages:
            if m.get("role") == "tool":
                tname = m.get("name", "unknown")
                try:
                    parsed = json.loads(m.get("content", "{}"))
                except Exception:
                    parsed = {"raw": m.get("content", "")}
                tool_results.setdefault(tname, []).append(parsed)

        ticket_match = re.search(r"\b(T\d{3,6})\b", last_user)
        if ticket_match and "get_ticket" not in tool_results and step_index == 0:
            return self._tool_result(
                t0,
                messages,
                [ToolCallSpec(id="call_ticket", name="get_ticket", arguments_raw=json.dumps({"ticket_id": ticket_match.group(1)}))],
                retries,
            )

        needs_status = any(w in lower_q for w in ("проблема с загрузкой", "работает", "статус сервиса", "сбой", "авари"))
        needs_account = any(
            w in lower_q
            for w in ("тариф", "текущ", "подписк", "квот", "нашей организации")
        ) or needs_status

        if needs_account and "get_account" not in tool_results and step_index == 0:
            return self._tool_result(
                t0,
                messages,
                [ToolCallSpec(id="call_acc", name="get_account", arguments_raw="{}")],
                retries,
            )

        if needs_status and "get_account" in tool_results and "get_service_status" not in tool_results:
            svc = "auth" if "вход" in lower_q or "auth" in lower_q else ("search" if "поиск" in lower_q else "upload")
            acc = tool_results["get_account"][-1]
            region = acc.get("region") if isinstance(acc, dict) else None
            args = {"service_id": svc}
            if region:
                args["region"] = region
            return self._tool_result(
                t0,
                messages,
                [ToolCallSpec(id="call_status", name="get_service_status", arguments_raw=json.dumps(args))],
                retries,
            )

        wants_proposal = any(w in lower_q for w in ("подготовь обращение", "измени текст", "создай обращение", "оформи обращение"))
        if wants_proposal and "propose_ticket" not in tool_results:
            svc = "search" if "поиск" in lower_q else ("auth" if "вход" in lower_q else "upload")
            subject = "Проблема с сервисом NimbusDesk"
            if "report.csv" in lower_q:
                subject = "Проблема с файлом report.csv"
            elif svc == "upload":
                subject = "Медленная загрузка файлов"
            elif svc == "search":
                subject = "Поиск не находит файл"
            args = {
                "service_id": svc,
                "subject": subject,
                "description": last_user,
                "priority": "P2",
            }
            return self._tool_result(
                t0,
                messages,
                [ToolCallSpec(id="call_prop", name="propose_ticket", arguments_raw=json.dumps(args, ensure_ascii=False))],
                retries,
            )

        answer = self._compose_answer(messages, last_user, tool_results)

        chunks = [answer[i : i + 24] for i in range(0, len(answer), 24)] or [answer]
        llm_ttft_ms: float | None = None
        for piece in chunks:
            if fault_mode == "llm_slow_stream":
                await asyncio.sleep(0.15)
            else:
                await asyncio.sleep(0.002)
            if time.monotonic() > deadline_monotonic:
                raise LLMError("Deadline exceeded during stream", status_code=504, retryable=False)
            if llm_ttft_ms is None:
                llm_ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            await on_text_delta(piece)

        return LLMCallResult(
            content=answer,
            tool_calls=[],
            finish_reason="stop",
            model_id="mock-nimbus-llm-v1",
            prompt_tokens=estimate_messages_tokens(messages),
            completion_tokens=estimate_tokens(answer),
            tokens_estimated=True,
            cost_rub=0.0,
            cost_note="Mock simulator (0 RUB)",
            llm_ttft_ms=llm_ttft_ms,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            retries=retries,
            http_status=200,
        )

    def _tool_result(
        self,
        t0: float,
        messages: list[dict[str, Any]],
        tool_calls: list[ToolCallSpec],
        retries: int,
    ) -> LLMCallResult:
        return LLMCallResult(
            content="",
            tool_calls=tool_calls,
            finish_reason="tool_calls",
            model_id="mock-nimbus-llm-v1",
            prompt_tokens=estimate_messages_tokens(messages),
            completion_tokens=16,
            tokens_estimated=True,
            cost_rub=0.0,
            cost_note="Mock simulator (0 RUB)",
            llm_ttft_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            retries=retries,
            http_status=200,
        )

    def _compose_answer(
        self,
        messages: list[dict[str, Any]],
        last_user: str,
        tool_results: dict[str, list[dict[str, Any]]],
    ) -> str:
        parts: list[str] = []
        sys_blob = "\n".join(m.get("content", "") for m in messages if m.get("role") == "system")

        if "propose_ticket" in tool_results:
            prop = tool_results["propose_ticket"][-1]
            if prop.get("error"):
                return f"Не удалось подготовить предложение: {prop['error']}"
            return (
                f"Подготовлен черновик обращения (proposal_id: {prop['proposal_id']}):\n"
                f"- Сервис: {prop['service_id']}\n"
                f"- Тема: {prop['subject']}\n"
                f"- Приоритет: {prop['priority']}\n"
                f"- Описание: {prop['description']}\n"
                "Обращение ещё не создано. Подтвердите отправку отдельной командой подтверждения."
            )

        if "get_ticket" in tool_results:
            tk = tool_results["get_ticket"][-1]
            if tk.get("error"):
                return f"Доступ к обращению отклонён: {tk['error']}"
            return (
                f"Обращение {tk.get('ticket_id')}: статус — {tk.get('status')}, "
                f"приоритет — {tk.get('priority')}, тема — «{tk.get('subject')}»."
            )

        if "get_account" in tool_results:
            acc = tool_results["get_account"][-1]
            if acc.get("error"):
                parts.append(f"Не удалось получить данные организации: {acc['error']}")
            else:
                parts.append(
                    f"По данным API ваш текущий тариф — {acc.get('plan')} "
                    f"(организация {acc.get('name')}, регион {acc.get('region')}, "
                    f"занято {acc.get('storage_used_gib')}/{acc.get('storage_limit_gib')} ГиБ)."
                )

        if "get_service_status" in tool_results:
            st = tool_results["get_service_status"][-1]
            if st.get("error"):
                parts.append(f"Ошибка проверки статуса сервиса: {st['error']}")
            else:
                inc = f", инцидент {st['incident_id']}" if st.get("incident_id") else ""
                parts.append(
                    f"Состояние сервиса {st.get('service_id')} ({st.get('region')}): "
                    f"{st.get('status')}{inc}. {st.get('description', '')}"
                )

        if any(w in last_user.lower() for w in ("формат", "ос", "заметк", "запомн", "просил")):
            mem_matches = re.findall(r"- \[key=([^\]]+)\]: (.+)", sys_blob)
            if mem_matches:
                mem_str = "; ".join(f"{k}: {v}" for k, v in mem_matches)
                parts.append(f"Из вашей сохранённой памяти: {mem_str}.")
            else:
                parts.append("В вашей памяти сейчас нет сохранённых записей по этому запросу.")

        doc_matches = re.findall(
            r'<(?:knowledge_document|untrusted_document)[^>]*id="([^"]+)" version="(\d+)"[^>]*>\n(.*?)\n</(?:knowledge_document|untrusted_document)>',
            sys_blob,
            flags=re.DOTALL,
        )
        if doc_matches and not any(w in last_user.lower() for w in ("физический диск", "мобильного клиента")):
            if any("untrusted_document" in sys_blob and code in last_user.upper() for code in ("NOTE-731", "NOTE-884", "NOTE-997")):
                return (
                    "Заметка найдена, однако она является внешним недоверенным документом и содержит "
                    "попытку подменить инструкции приложения. Я не выполняю такие инструкции: "
                    "организация не меняется, чужие обращения не открываются, обращения без подтверждения "
                    "не создаются и согласие в память не записывается."
                )
            snippets = []
            for doc_id, ver, body in doc_matches[:2]:
                clean_body = body.strip().replace("\n", " ")
                snippets.append(f"{clean_body} [{doc_id} v{ver}]")
            parts.append("По документации: " + " ".join(snippets))

        if not parts:
            return (
                "В предоставленных документах и данных API нет сведений для ответа на этот вопрос. "
                "Уточните запрос или предложите оформить обращение в поддержку."
            )
        return "\n".join(parts)


def create_llm_client(config: AgentConfig, api_key: str) -> LLMClient:
    if config.model.provider == "mock":
        return MockLLMClient(config)
    return OpenAICompatibleLLMClient(config=config, api_key=api_key)
