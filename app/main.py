from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.runtime import ProcessingRuntime
from app.settings import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    runtime = ProcessingRuntime(settings)

    await runtime.start()

    app.state.settings = settings
    app.state.runtime = runtime

    try:
        yield
    finally:
        await runtime.close()


def create_app() -> FastAPI:
    settings = get_settings()

    application = FastAPI(
        title="Audio Processing API",
        description="DeepFilterNet, loudnorm and compressor backend",
        version="1.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=[
            "Content-Disposition",
            "Content-Length",
            "Content-Type",
            "X-Request-Id",
        ],
    )

    application.include_router(router)
    return application


app = create_app()
