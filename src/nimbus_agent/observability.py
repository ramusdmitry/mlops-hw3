"""OpenTelemetry tracing (Arize Phoenix OTLP) and sanitized local trace recorder."""

from __future__ import annotations

import json
import re
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Any, Iterator

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from nimbus_agent.config import RuntimeSettings

_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)
_SK_RE = re.compile(r"\b(sk-[A-Za-z0-9_\-]{10,}|tok_[A-Za-z0-9_\-]{6,})\b")
_SENSITIVE_KEY_SUBSTRINGS = ("authorization", "api_key", "apikey", "secret", "password", "token")


def sanitize_text(text: str, extra_secrets: list[str] | None = None) -> str:
    out = _BEARER_RE.sub(r"\1[REDACTED]", text)
    out = _SK_RE.sub("[REDACTED]", out)
    if extra_secrets:
        for secret in extra_secrets:
            if secret and len(secret) >= 6:
                out = out.replace(secret, "[REDACTED]")
    return out


def sanitize_value(value: Any, extra_secrets: list[str] | None = None) -> Any:
    if isinstance(value, str):
        return sanitize_text(value, extra_secrets)
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_lower = str(k).lower()
            if any(s in key_lower for s in _SENSITIVE_KEY_SUBSTRINGS) and key_lower not in (
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "max_output_tokens",
                "max_context_tokens",
                "tokens_estimated",
                "input_tokens",
                "output_tokens",
            ):
                sanitized[k] = "[REDACTED]"
            else:
                sanitized[k] = sanitize_value(v, extra_secrets)
        return sanitized
    if isinstance(value, list):
        return [sanitize_value(item, extra_secrets) for item in value]
    return value


class LocalTraceCollector(SpanProcessor):
    """Captures finished spans in memory by trace_id for deterministic local persistence."""

    def __init__(self, extra_secrets: list[str] | None = None, max_traces: int = 500) -> None:
        self._lock = threading.Lock()
        self._spans: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._order: list[str] = []
        self._extra_secrets = extra_secrets or []
        self._max_traces = max_traces

    def on_start(self, span: Any, parent_context: Any = None) -> None:  # pragma: no cover
        return None

    def on_end(self, span: ReadableSpan) -> None:
        ctx = span.context
        if ctx is None:
            return
        trace_id = f"{ctx.trace_id:032x}"
        span_id = f"{ctx.span_id:016x}"
        parent_id = f"{span.parent.span_id:016x}" if span.parent else None
        start_ns = span.start_time or 0
        end_ns = span.end_time or start_ns
        duration_ms = round((end_ns - start_ns) / 1_000_000.0, 3)

        attrs: dict[str, Any] = {}
        if span.attributes:
            for k, v in span.attributes.items():
                attrs[k] = sanitize_value(v, self._extra_secrets)

        events = []
        for ev in span.events:
            events.append(
                {
                    "name": ev.name,
                    "timestamp_ns": ev.timestamp,
                    "attributes": sanitize_value(dict(ev.attributes or {}), self._extra_secrets),
                }
            )

        record = {
            "trace_id": trace_id,
            "span_id": span_id,
            "parent_span_id": parent_id,
            "name": span.name,
            "start_time_ns": start_ns,
            "end_time_ns": end_ns,
            "duration_ms": duration_ms,
            "status": str(span.status.status_code.name if span.status else "UNSET"),
            "status_description": span.status.description if span.status else None,
            "attributes": attrs,
            "events": events,
        }
        with self._lock:
            if trace_id not in self._spans:
                self._order.append(trace_id)
                if len(self._order) > self._max_traces:
                    oldest = self._order.pop(0)
                    self._spans.pop(oldest, None)
            self._spans[trace_id].append(record)

    def get_spans(self, trace_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._spans.get(trace_id, []))

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


class TracingManager:
    """Sets up OTel TracerProvider exporting to Arize Phoenix + LocalTraceCollector."""

    def __init__(self, settings: RuntimeSettings | None = None) -> None:
        self.settings = settings or RuntimeSettings()
        self.secrets = self.settings.secret_values()
        self.collector = LocalTraceCollector(extra_secrets=self.secrets)
        self._provider: TracerProvider | None = None
        self._initialized = False

    def init(self) -> trace.Tracer:
        if self._initialized and self._provider is not None:
            return self._provider.get_tracer("nimbus_agent")

        resource = Resource.create(
            {
                "service.name": self.settings.otel_service_name,
                "openinference.project.name": "nimbusdesk-support-agent",
            }
        )
        provider = TracerProvider(resource=resource)
        provider.add_span_processor(self.collector)

        if self.settings.enable_otlp_export and self.settings.otel_exporter_otlp_traces_endpoint:
            exporter = OTLPSpanExporter(
                endpoint=self.settings.otel_exporter_otlp_traces_endpoint,
                timeout=3.0,
            )
            provider.add_span_processor(
                BatchSpanProcessor(
                    exporter,
                    max_export_batch_size=64,
                    schedule_delay_millis=500,
                )
            )

        trace.set_tracer_provider(provider)
        self._provider = provider
        self._initialized = True
        return provider.get_tracer("nimbus_agent")

    @property
    def tracer(self) -> trace.Tracer:
        if not self._initialized:
            return self.init()
        assert self._provider is not None
        return self._provider.get_tracer("nimbus_agent")

    def set_safe_attribute(self, span: trace.Span, key: str, value: Any) -> None:
        clean = sanitize_value(value, self.secrets)
        if isinstance(clean, (dict, list)):
            text = json.dumps(clean, ensure_ascii=False)
            if len(text) > 16000:
                text = text[:16000] + "...[truncated]"
            span.set_attribute(key, text)
        elif clean is not None:
            if isinstance(clean, str) and len(clean) > 16000:
                clean = clean[:16000] + "...[truncated]"
            span.set_attribute(key, clean)

    @contextmanager
    def span(
        self,
        name: str,
        openinference_kind: str = "CHAIN",
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[trace.Span]:
        with self.tracer.start_as_current_span(name) as sp:
            sp.set_attribute("openinference.span.kind", openinference_kind)
            if attributes:
                for k, v in attributes.items():
                    self.set_safe_attribute(sp, k, v)
            t0 = time.perf_counter()
            try:
                yield sp
            finally:
                sp.set_attribute("nimbus.duration_ms", round((time.perf_counter() - t0) * 1000.0, 3))

    def shutdown(self) -> None:
        if self._provider is not None:
            try:
                self._provider.force_flush(timeout_millis=2000)
                self._provider.shutdown()
            except Exception:
                pass


_tracing_manager: TracingManager | None = None


def get_tracing_manager(settings: RuntimeSettings | None = None) -> TracingManager:
    global _tracing_manager
    if _tracing_manager is None:
        _tracing_manager = TracingManager(settings=settings)
        _tracing_manager.init()
    return _tracing_manager
