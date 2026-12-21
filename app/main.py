import asyncio
from contextlib import asynccontextmanager
import logging
from typing import Callable, Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import settings
from app.api.api_router import api_router
from app.services.audio_privacy_service import run_scheduled_audio_purge_once
from app.services.presentation_processing_pipeline import (
    recover_interrupted_presentation_runs,
)
from app.services.startup_recovery import recover_interrupted_work

logger = logging.getLogger(__name__)

# Proposed periodic sweep cadence (60 minutes); file retention stays AUDIO_RETENTION_HOURS (default 24h).
AUDIO_PURGE_INTERVAL_SECONDS: float = 3600.0


def _run_startup_recovery() -> None:
    """Mark work left unfinished by the previous process as failed and retryable."""
    for recover in (recover_interrupted_presentation_runs, recover_interrupted_work):
        try:
            recover()
        except Exception as exc:
            logger.error(
                "Startup recovery skipped due to unexpected error: %s",
                exc,
                exc_info=True,
            )


def _is_periodic_purge_enabled() -> bool:
    """Hook allowing tests to disable or explicitly enable lifespan periodic audio purge."""
    return True


def _run_scheduled_audio_purge() -> int:
    """Run one synchronous expired-audio sweep with its own DB session."""
    return run_scheduled_audio_purge_once()


async def _periodic_audio_purge_loop(
    stop_event: asyncio.Event,
    interval_seconds: float,
    purge_fn: Callable[[], int],
    trigger_event: Optional[asyncio.Event] = None,
) -> None:
    """
    Periodically run expired-audio cleanup in a worker thread without overlapping sweeps.
    An exception in one sweep is logged and never stops subsequent scheduled sweeps.
    """
    while not stop_event.is_set():
        wait_tasks = [asyncio.create_task(stop_event.wait())]
        if trigger_event is not None:
            wait_tasks.append(asyncio.create_task(trigger_event.wait()))

        try:
            _, pending = await asyncio.wait(
                wait_tasks,
                timeout=interval_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        finally:
            if trigger_event is not None and trigger_event.is_set():
                trigger_event.clear()

        if stop_event.is_set():
            break

        try:
            await asyncio.to_thread(purge_fn)
        except Exception as exc:
            logger.error(
                "Periodic expired-audio purge iteration failed (continuing schedule): %s",
                exc,
                exc_info=True,
            )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # 1. Recover interrupted work BEFORE sweeping expired audio (P0 -> P1 order).
    _run_startup_recovery()

    # 2. Run initial expired-audio sweep at startup, then repeat every AUDIO_PURGE_INTERVAL_SECONDS.
    stop_event = asyncio.Event()
    purge_task: Optional[asyncio.Task] = None
    if _is_periodic_purge_enabled():
        try:
            await asyncio.to_thread(_run_scheduled_audio_purge)
        except Exception as exc:
            logger.error(
                "Initial startup expired-audio purge failed (scheduler will continue): %s",
                exc,
                exc_info=True,
            )
        purge_task = asyncio.create_task(
            _periodic_audio_purge_loop(
                stop_event=stop_event,
                interval_seconds=AUDIO_PURGE_INTERVAL_SECONDS,
                purge_fn=_run_scheduled_audio_purge,
            )
        )

    try:
        yield
    finally:
        stop_event.set()
        if purge_task is not None:
            await purge_task


app = FastAPI(
    title=settings.PROJECT_NAME,
    # The API description is a map for attackers; publish it only while developing.
    openapi_url=f"{settings.API_V1_STR}/openapi.json" if settings.DEBUG else None,
    docs_url=f"{settings.API_V1_STR}/docs" if settings.DEBUG else None,
    redoc_url=f"{settings.API_V1_STR}/redoc" if settings.DEBUG else None,
    lifespan=lifespan,
)

# Set CORS middleware
if settings.CORS_ORIGINS or settings.CORS_ORIGIN_REGEX:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[str(origin) for origin in settings.CORS_ORIGINS],
        allow_origin_regex=settings.CORS_ORIGIN_REGEX or None,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

# Include API Router
# Reload trigger: 2026-11-23 qwen2.5:3b & whisper-small upgrade
app.include_router(api_router, prefix=settings.API_V1_STR)


@app.get("/")
def root():
    return {
        "message": f"Welcome to {settings.PROJECT_NAME}",
        "health": f"{settings.API_V1_STR}/health",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=True)
