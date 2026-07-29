import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from runtime import ProcessingRuntime
from settings import Settings
from utils.commands import CommandError, run_command


class NormalizeError(RuntimeError):
    """Raised when loudness normalization cannot be completed."""


@dataclass(frozen=True, slots=True)
class NormalizeOptions:
    target_loudness_lufs: float
    true_peak_dbtp: float
    loudness_range_lu: float
    requested_offset_db: float = 0.0


async def normalize_audio(
    input_path: Path,
    output_path: Path,
    work_dir: Path,
    *,
    settings: Settings,
    runtime: ProcessingRuntime,
    options: NormalizeOptions,
) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    target = _format_number(options.target_loudness_lufs)
    true_peak = _format_number(options.true_peak_dbtp)
    loudness_range = _format_number(options.loudness_range_lu)

    filter_prefix = (
        "aformat=channel_layouts=mono,"
        if settings.mono_mixdown
        else ""
    )
    measure_filter = filter_prefix + (
        f"loudnorm=I={target}:TP={true_peak}:LRA={loudness_range}:"
        "print_format=json"
    )
    measure_command = [
        settings.ffmpeg_command,
        "-hide_banner",
        "-nostdin",
        "-nostats",
        "-i",
        str(input_path),
        "-vn",
        "-af",
        measure_filter,
        "-threads",
        str(settings.ffmpeg_threads_per_job),
        "-f",
        "null",
        "-",
    ]

    async with runtime.ffmpeg_slots:
        try:
            measurement = await run_command(
                measure_command,
                timeout_seconds=settings.process_timeout_seconds,
            )
        except CommandError as exc:
            raise NormalizeError(str(exc)) from exc

        statistics = _parse_loudnorm_statistics(measurement.stderr)
        _validate_loudnorm_statistics(statistics)

        normalize_filter = filter_prefix + (
            "loudnorm="
            f"I={target}:TP={true_peak}:LRA={loudness_range}:"
            f"measured_I={statistics['input_i']}:"
            f"measured_TP={statistics['input_tp']}:"
            f"measured_LRA={statistics['input_lra']}:"
            f"measured_thresh={statistics['input_thresh']}:"
            f"offset={statistics['target_offset']}:"
            "linear=true:print_format=summary"
        )
        normalize_command = [
            settings.ffmpeg_command,
            "-hide_banner",
            "-nostdin",
            "-nostats",
            "-y",
            "-i",
            str(input_path),
            "-vn",
            "-af",
            normalize_filter,
            "-ar",
            str(settings.processing_sample_rate),
        ]
        if settings.mono_mixdown:
            normalize_command.extend(["-ac", "1"])
        normalize_command.extend(
            [
                "-c:a",
                "pcm_s16le",
                "-threads",
                str(settings.ffmpeg_threads_per_job),
                str(output_path),
            ]
        )

        try:
            await run_command(
                normalize_command,
                timeout_seconds=settings.process_timeout_seconds,
            )
        except CommandError as exc:
            raise NormalizeError(str(exc)) from exc

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise NormalizeError("Loudnorm produced an empty output file")

    return output_path


def parse_normalize_options(options: str, settings: Settings) -> NormalizeOptions:
    target = _parse_option(
        options,
        marker_pattern=r"(?:\[\]|\[(?:I|LUFS)\])",
        display_name="I",
    )
    true_peak = _parse_option(
        options,
        marker_pattern=r"\[TP\]",
        display_name="TP",
    )
    loudness_range = _parse_option(
        options,
        marker_pattern=r"\[LRA\]",
        display_name="LRA",
    )
    requested_offset = _parse_option(
        options,
        marker_pattern=r"\[OFFSET\]",
        display_name="OFFSET",
    )

    target = (
        settings.target_loudness_lufs
        if target is None
        else target
    )
    true_peak = (
        settings.true_peak_dbtp
        if true_peak is None
        else true_peak
    )
    loudness_range = (
        settings.loudness_range_lu
        if loudness_range is None
        else loudness_range
    )
    requested_offset = 0.0 if requested_offset is None else requested_offset
    adjusted_target = target + requested_offset

    if not -70 <= adjusted_target <= -5:
        raise NormalizeError("I plus OFFSET must be between -70 and -5 LUFS")
    if not -9 <= true_peak <= 0:
        raise NormalizeError("TP must be between -9 and 0 dBTP")
    if not 1 <= loudness_range <= 50:
        raise NormalizeError("LRA must be between 1 and 50 LU")

    return NormalizeOptions(
        target_loudness_lufs=adjusted_target,
        true_peak_dbtp=true_peak,
        loudness_range_lu=loudness_range,
        requested_offset_db=requested_offset,
    )


def _parse_option(
    options: str,
    *,
    marker_pattern: str,
    display_name: str,
) -> float | None:
    marker = re.search(marker_pattern, options, re.IGNORECASE)
    if marker is None:
        return None

    number_pattern = r"[-+]?(?:\d+(?:[.,]\d*)?|[.,]\d+)"
    match = re.search(
        rf"{marker_pattern}\s*({number_pattern})",
        options,
        re.IGNORECASE,
    )
    if match is None:
        raise NormalizeError(f"{display_name} must contain a numeric value")

    return float(match.group(1).replace(",", "."))


def _parse_loudnorm_statistics(stderr: str) -> dict[str, Any]:
    required = {
        "input_i",
        "input_tp",
        "input_lra",
        "input_thresh",
        "target_offset",
    }

    for candidate in reversed(re.findall(r"\{[\s\S]*?\}", stderr)):
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if required.issubset(data):
            return data

    raise NormalizeError("FFmpeg loudnorm did not return valid measurements")


def _validate_loudnorm_statistics(statistics: dict[str, Any]) -> None:
    for key in (
        "input_i",
        "input_tp",
        "input_lra",
        "input_thresh",
        "target_offset",
    ):
        try:
            value = float(statistics[key])
        except (TypeError, ValueError) as exc:
            raise NormalizeError(
                "The input audio does not have measurable loudness"
            ) from exc
        if value != value or value in {float("inf"), float("-inf")}:
            raise NormalizeError(
                "The input audio does not have measurable loudness"
            )


def _format_number(value: float) -> str:
    return f"{value:g}"
