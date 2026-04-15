from __future__ import annotations

from typing import Any

from loguru import logger

from backend.api.app.settings import get_settings
from backend.db.session import engine

_TRACING_CONFIGURED = False


def configure_tracing(app: Any | None = None) -> None:
    global _TRACING_CONFIGURED
    if _TRACING_CONFIGURED:
        return

    settings = get_settings()
    if not settings.otel_enabled:
        logger.info("OTEL tracing disabled")
        return

    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
        from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except Exception as exc:  # pragma: no cover - optional dependency
        logger.warning("OpenTelemetry dependencies unavailable: {}", exc)
        return

    resource = Resource.create(
        {
            "service.name": settings.otel_service_name,
            "service.namespace": "skinwatch",
            "deployment.environment": settings.environment,
        }
    )
    provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(
        endpoint=settings.otel_exporter_otlp_endpoint,
        insecure=settings.otel_exporter_otlp_insecure,
    )
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)

    if app is not None:
        FastAPIInstrumentor.instrument_app(app)
    HTTPXClientInstrumentor().instrument()
    SQLAlchemyInstrumentor().instrument(engine=engine)

    _TRACING_CONFIGURED = True
    logger.info(
        "OTEL tracing enabled. endpoint={} service={}",
        settings.otel_exporter_otlp_endpoint,
        settings.otel_service_name,
    )
