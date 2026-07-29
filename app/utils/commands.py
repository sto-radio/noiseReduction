import asyncio
from dataclasses import dataclass
from typing import Mapping


class CommandError(RuntimeError):
    """Raised when an external command cannot be completed."""


@dataclass(frozen=True, slots=True)
class CommandResult:
    stdout: str
    stderr: str


async def run_command(
    command: list[str],
    *,
    timeout_seconds: int,
    environment: Mapping[str, str] | None = None,
) -> CommandResult:
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=environment,
        )
    except FileNotFoundError as exc:
        raise CommandError(f"Command not found: {command[0]}") from exc

    try:
        stdout, stderr = await asyncio.wait_for(
            process.communicate(),
            timeout=timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        process.kill()
        await process.communicate()
        raise CommandError(
            f"Command timed out after {timeout_seconds} seconds: {command[0]}"
        ) from exc
    except asyncio.CancelledError:
        if process.returncode is None:
            process.kill()
            await process.communicate()
        raise

    stdout_text = stdout.decode("utf-8", errors="replace")
    stderr_text = stderr.decode("utf-8", errors="replace")

    if process.returncode != 0:
        raise CommandError(
            f"Command failed with exit code {process.returncode}: {command[0]}\n"
            f"{stderr_text[-4_000:]}"
        )

    return CommandResult(stdout=stdout_text, stderr=stderr_text)
