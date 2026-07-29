import asyncio
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from runtime import ProcessingRuntime
from settings import Settings
from utils.commands import CommandError, CommandResult, run_command


class DenoiseError(RuntimeError):
    """Raised when audio denoising cannot be completed."""


@dataclass(frozen=True, slots=True)
class DenoiseOptions:
    atten_lim_db: float | None = None


async def denoise_audio(
    input_path: Path,
    output_path: Path,
    work_dir: Path,
    *,
    settings: Settings,
    runtime: ProcessingRuntime,
    options: DenoiseOptions | None = None,
) -> Path:
    options = options or DenoiseOptions()
    work_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    prepared_path = work_dir / "prepared_48k.wav"
    deepfilter_dir = work_dir / "deepfilter"
    deepfilter_dir.mkdir(parents=True, exist_ok=True)

    await _prepare_audio(
        input_path=input_path,
        output_path=prepared_path,
        settings=settings,
        runtime=runtime,
    )

    await _run_deepfilter(
        input_path=prepared_path,
        output_dir=deepfilter_dir,
        settings=settings,
        runtime=runtime,
        options=options,
    )

    deepfilter_output = _find_deepfilter_output(deepfilter_dir)
    await asyncio.to_thread(shutil.copyfile, deepfilter_output, output_path)

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise DenoiseError("DeepFilterNet produced an empty output file")

    return output_path


def parse_denoise_options(options: str) -> DenoiseOptions:
    token = re.search(r"\[attenLim\]", options, re.IGNORECASE)
    if token is None:
        return DenoiseOptions()

    match = re.search(
        r"\[attenLim\]\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))",
        options,
        re.IGNORECASE,
    )
    if match is None:
        raise DenoiseError("attenLim must contain a numeric value")

    atten_lim_db = float(match.group(1))
    if not 0 <= atten_lim_db <= 100:
        raise DenoiseError("attenLim must be between 0 and 100 dB")

    return DenoiseOptions(atten_lim_db=atten_lim_db)


async def _prepare_audio(
    *,
    input_path: Path,
    output_path: Path,
    settings: Settings,
    runtime: ProcessingRuntime,
) -> None:
    command = [
        settings.ffmpeg_command,
        "-hide_banner",
        "-nostdin",
        "-nostats",
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ar",
        str(settings.processing_sample_rate),
    ]
    if settings.denoise_mono_mixdown:
        command.extend(["-ac", "1"])
    command.extend(
        [
            "-c:a",
            "pcm_s16le",
            "-threads",
            str(settings.ffmpeg_threads_per_job),
            str(output_path),
        ]
    )

    async with runtime.ffmpeg_slots:
        await _run_denoise_command(
            command,
            timeout_seconds=settings.process_timeout_seconds,
        )


async def _run_deepfilter(
    *,
    input_path: Path,
    output_dir: Path,
    settings: Settings,
    runtime: ProcessingRuntime,
    options: DenoiseOptions,
) -> None:
    command = [
        settings.deepfilter_command,
        "-m",
        settings.deepfilter_model,
        str(input_path),
        "--output-dir",
        str(output_dir),
    ]
    if options.atten_lim_db is not None:
        command.extend(["--atten-lim", f"{options.atten_lim_db:g}"])

    environment = os.environ.copy()
    thread_count = str(settings.deepfilter_threads_per_job)
    environment.update(
        {
            "OMP_NUM_THREADS": thread_count,
            "MKL_NUM_THREADS": thread_count,
            "OPENBLAS_NUM_THREADS": thread_count,
            "NUMEXPR_NUM_THREADS": thread_count,
            "CUDA_VISIBLE_DEVICES": "",
        }
    )

    async with runtime.deepfilter_slots:
        await _run_denoise_command(
            command,
            timeout_seconds=settings.process_timeout_seconds,
            environment=environment,
        )


async def _run_denoise_command(
    command: list[str],
    *,
    timeout_seconds: int,
    environment: dict[str, str] | None = None,
) -> CommandResult:
    try:
        return await run_command(
            command,
            timeout_seconds=timeout_seconds,
            environment=environment,
        )
    except CommandError as exc:
        raise DenoiseError(str(exc)) from exc


def _find_deepfilter_output(output_dir: Path) -> Path:
    candidates = [
        path
        for path in output_dir.rglob("*.wav")
        if path.is_file() and path.stat().st_size > 0
    ]
    if not candidates:
        raise DenoiseError("DeepFilterNet did not generate a WAV file")
    return max(candidates, key=lambda path: path.stat().st_mtime)
