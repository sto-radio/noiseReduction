import logging
import shutil
import uuid
from pathlib import Path
from typing import Annotated, Literal, TypeGuard

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from processors.denoise import (
    DenoiseError,
    denoise_audio,
    parse_denoise_options,
)
from processors.normalize import (
    NormalizeError,
    normalize_audio,
    parse_normalize_options,
)


router = APIRouter()
logger = logging.getLogger(__name__)

Operation = Literal["denoise", "normalize", "compress", "process"]
ImplementedOperation = Literal["denoise", "normalize"]
AudioUpload = Annotated[
    UploadFile,
    File(description="Audio file to process"),
]
OutputExtension = Annotated[
    str,
    Query(alias="outExt", description="Requested output extension"),
]
XAudioOptions = Annotated[
    str,
    Query(
        description=(
            "XAUDIO options, for example: [attenLim]50 or "
            "[I]-23[TP]-1[LRA]15[OFFSET]0"
        )
    ),
]

SUPPORTED_OUTPUT_FORMATS = {"wav"}


@router.get("/health", tags=["system"])
async def health(request: Request) -> dict[str, object]:
    runtime = request.app.state.runtime
    settings = request.app.state.settings

    return {
        "status": "ok",
        "processing_device": "cpu",
        "deepfilter_model": settings.deepfilter_model,
        "limits": {
            "deepfilter_concurrency": settings.deepfilter_concurrency,
            "ffmpeg_concurrency": settings.ffmpeg_concurrency,
            "max_inflight_requests": settings.max_inflight_requests,
        },
        "runtime_ready": runtime is not None,
    }


@router.post(
    "/denoise/api/fileLoudnessNormalizer",
    tags=["audio"],
    summary="Remove background noise with DeepFilterNet",
)
async def denoise(
    request: Request,
    input_file: AudioUpload,
    out_ext: OutputExtension = ".wav",
    options: XAudioOptions = "",
):
    return await dispatch_audio(
        operation="denoise",
        request=request,
        input_file=input_file,
        out_ext=out_ext,
        options=options,
    )


@router.post(
    "/normalize/api/fileLoudnessNormalizer",
    tags=["audio"],
    summary="Normalize loudness with FFmpeg loudnorm",
)
async def normalize(
    request: Request,
    input_file: AudioUpload,
    out_ext: OutputExtension = ".wav",
    options: XAudioOptions = "",
):
    return await dispatch_audio(
        operation="normalize",
        request=request,
        input_file=input_file,
        out_ext=out_ext,
        options=options,
    )


@router.post(
    "/compress/api/fileLoudnessNormalizer",
    tags=["audio"],
    summary="Compress audio dynamics with FFmpeg acompressor",
)
async def compress(
    request: Request,
    input_file: AudioUpload,
    out_ext: OutputExtension = ".wav",
    options: XAudioOptions = "",
):
    return await dispatch_audio(
        operation="compress",
        request=request,
        input_file=input_file,
        out_ext=out_ext,
        options=options,
    )


@router.post(
    "/process/api/fileLoudnessNormalizer",
    tags=["audio"],
    summary="Run denoise, compression and loudness normalization",
)
async def process(
    request: Request,
    input_file: AudioUpload,
    out_ext: OutputExtension = ".wav",
    options: XAudioOptions = "",
):
    return await dispatch_audio(
        operation="process",
        request=request,
        input_file=input_file,
        out_ext=out_ext,
        options=options,
    )


@router.post(
    "/api/fileLoudnessNormalizer",
    tags=["compatibility"],
    summary="Legacy XAUDIO denoise endpoint",
    deprecated=True,
)
async def legacy_denoise(
    request: Request,
    input_file: AudioUpload,
    out_ext: OutputExtension = ".wav",
    options: XAudioOptions = "",
):
    return await dispatch_audio(
        operation="denoise",
        request=request,
        input_file=input_file,
        out_ext=out_ext,
        options=options,
    )


def is_implemented_operation(
    operation: Operation,
) -> TypeGuard[ImplementedOperation]:
    return operation in {"denoise", "normalize"}


async def dispatch_audio(
    *,
    operation: Operation,
    request: Request,
    input_file: UploadFile,
    out_ext: str,
    options: str,
):
    output_format = normalize_output_extension(out_ext)

    if is_implemented_operation(operation):
        return await handle_audio(
            operation=operation,
            request=request,
            input_file=input_file,
            output_format=output_format,
            options=options,
        )

    await input_file.close()
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail={
            "message": f"The {operation} processor is not implemented yet",
            "operation": operation,
            "filename": input_file.filename,
            "output_format": output_format,
            "options": options,
        },
    )


async def handle_audio(
    *,
    operation: ImplementedOperation,
    request: Request,
    input_file: UploadFile,
    output_format: str,
    options: str,
) -> FileResponse:
    settings = request.app.state.settings
    runtime = request.app.state.runtime

    request_id = uuid.uuid4().hex
    workspace = settings.work_dir / request_id
    input_path = workspace / "input.wav"
    output_path = workspace / "output.wav"
    cleanup_after_response = False

    try:
        try:
            if operation == "denoise":
                processor = denoise_audio
                processor_options = parse_denoise_options(options)
            else:
                processor = normalize_audio
                processor_options = parse_normalize_options(options, settings)
        except (DenoiseError, NormalizeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
                headers={"X-Request-Id": request_id},
            ) from exc

        async with runtime.request_slots:
            workspace.mkdir(parents=True, exist_ok=False)

            await save_upload(
                upload=input_file,
                destination=input_path,
                max_bytes=settings.max_upload_mb * 1024 * 1024,
            )

            try:
                await processor(
                    input_path=input_path,
                    output_path=output_path,
                    work_dir=workspace / operation,
                    settings=settings,
                    runtime=runtime,
                    options=processor_options,
                )
            except (DenoiseError, NormalizeError) as exc:
                logger.exception(
                    "Audio processing failed operation=%s request_id=%s",
                    operation,
                    request_id,
                )
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=str(exc),
                    headers={"X-Request-Id": request_id},
                ) from exc

        response = FileResponse(
            path=output_path,
            media_type=media_type_for(output_format),
            filename="output.wav",
            headers={
                "Cache-Control": "no-store",
                "X-Request-Id": request_id,
            },
            background=BackgroundTask(cleanup_workspace, workspace),
        )
        cleanup_after_response = True
        return response
    finally:
        await input_file.close()
        if not cleanup_after_response:
            cleanup_workspace(workspace)


async def save_upload(
    *,
    upload: UploadFile,
    destination: Path,
    max_bytes: int,
) -> None:
    written = 0

    with destination.open("wb") as output:
        while chunk := await upload.read(1024 * 1024):
            written += len(chunk)
            if written > max_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail="Audio file is too large",
                )
            output.write(chunk)

    if written == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded audio file is empty",
        )


def cleanup_workspace(workspace: Path) -> None:
    shutil.rmtree(workspace, ignore_errors=True)


def media_type_for(output_format: str) -> str:
    if output_format != "wav":
        raise ValueError(f"Unsupported media type: {output_format}")
    return "audio/wav"


def normalize_output_extension(value: str) -> str:
    normalized = value.strip().lower().lstrip(".")
    if normalized == "wave":
        normalized = "wav"
    if normalized not in SUPPORTED_OUTPUT_FORMATS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unsupported output format: {value}",
        )
    return normalized
