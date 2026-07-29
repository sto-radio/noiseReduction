import asyncio

from app.settings import Settings


class ProcessingRuntime:
    def __init__(self, settings: Settings) -> None:
        self.deepfilter_slots = asyncio.Semaphore(
            settings.deepfilter_concurrency
        )
        self.ffmpeg_slots = asyncio.Semaphore(
            settings.ffmpeg_concurrency
        )
        self.request_slots = asyncio.Semaphore(
            settings.max_inflight_requests
        )

    async def start(self) -> None:
        """Inicializa futuros pools o modelos persistentes."""
        pass

    async def close(self) -> None:
        """Libera futuros pools o procesos persistentes."""
        pass
