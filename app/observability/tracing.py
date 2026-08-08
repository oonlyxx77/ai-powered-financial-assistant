"""OpenTelemetry tracing setup — optional, with a no-op fallback.

Design goals:
  - Zero overhead and zero new dependency when tracing is off (the default).
  - If `opentelemetry` isn't installed OR TRACING_ENABLED is false, `get_tracer`
    returns a no-op tracer whose spans do nothing — so the whole app (and all
    tests) run unchanged.
  - When enabled, spans export via OTLP to a collector/Jaeger (or to the console
    for a quick look with no backend).

Why tracing (not just the p50/p95 metrics): a research request is a multi-stage
pipeline (gather -> index -> retrieve -> generate -> faithfulness). Tracing shows
each request as a WATERFALL of nested spans, which is the natural way to see
where a slow request spent its time — exactly the agentic-pipeline story.

Gotcha: run uvicorn WITHOUT --reload when tracing; the reloader breaks OTel
instrumentation.
"""
from __future__ import annotations

from contextlib import contextmanager

_configured = False
_status = "off"  # "off" | "active" | "enabled-but-otel-missing"


def tracing_status() -> str:
    return _status


class _NoopSpan:
    def set_attribute(self, *_a, **_k):
        return None

    def record_exception(self, *_a, **_k):
        return None


class _NoopTracer:
    @contextmanager
    def start_as_current_span(self, _name, *_a, **_k):
        yield _NoopSpan()


def setup_tracing(settings) -> bool:
    """Configure the global tracer provider. Returns True if real tracing is on,
    False if it fell back to no-op (disabled or otel not installed)."""
    global _configured, _status
    if _configured:
        return True
    if not getattr(settings, "tracing_enabled", False):
        _status = "off"
        return False
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
    except ImportError:
        _status = "enabled-but-otel-missing"
        print("[tracing] TRACING_ENABLED=true but opentelemetry packages are not "
              "installed — tracing is OFF. Install: pip install opentelemetry-api "
              "opentelemetry-sdk opentelemetry-instrumentation-fastapi opentelemetry-exporter-otlp")
        return False

    resource = Resource.create({"service.name": settings.otel_service_name})
    provider = TracerProvider(resource=resource)

    if settings.otel_exporter == "console":
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    else:  # "otlp"
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.otel_endpoint, insecure=True))
        )

    trace.set_tracer_provider(provider)
    _configured = True
    _status = "active"
    print(f"[tracing] active → service={settings.otel_service_name} "
          f"exporter={settings.otel_exporter} endpoint={settings.otel_endpoint}")
    return True


def get_tracer(name: str = "fra"):
    """Return a tracer. Real OTel proxy tracer if installed (it picks up whatever
    provider setup_tracing set), else a no-op tracer."""
    try:
        from opentelemetry import trace

        return trace.get_tracer(name)
    except ImportError:
        return _NoopTracer()


def annotate_current_span(**attributes) -> None:
    """Attach attributes (ticker, cost, faithfulness, …) to the active span.
    No-op if otel isn't installed or no span is active."""
    try:
        from opentelemetry import trace

        span = trace.get_current_span()
        for k, v in attributes.items():
            if v is not None:
                span.set_attribute(k, v)
    except Exception:  # noqa: BLE001 — telemetry must never break the request
        pass
