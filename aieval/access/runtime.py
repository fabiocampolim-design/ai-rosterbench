"""Linux one-shot subscription clients. No shell, ambient login discovery or API fallback."""

import asyncio
import os
from hashlib import file_digest
from pathlib import Path

from pydantic import Field

from .errors import Refused, Unavailable
from .packet_meter import CURRENT
from .registry import Frozen


class AgentRuntime(Frozen):
    """Explicit trusted CLI binary and its dedicated, already signed-in client directory."""

    program: Path = Field(repr=False)
    profile: Path = Field(repr=False)

    def inspect(self, name: str):
        if name not in ("codex", "claude"):
            raise Refused("Unknown subscription client")
        program = self.program.resolve(strict=True)
        profile = self.profile.resolve(strict=True)
        if not program.is_file() or not os.access(program, os.X_OK):
            raise Unavailable("Expected a runnable client")
        if not profile.is_dir() or profile.name != "." + name:
            raise Refused("Select the matching client profile directory")
        with program.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        return AgentRuntime(program=program, profile=profile), digest


def _sandbox(runtime, name, args):
    # Only the official client's own profile is visible. Its writes, the work
    # folder and /tmp disappear with this namespace. Provider access needs network.
    home = "/home/agent"
    command = [
        "/usr/bin/bwrap",
        "--die-with-parent",
        "--new-session",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--clearenv",
    ]
    for path in (
        "/usr",
        "/bin",
        "/lib",
        "/lib64",
        "/etc/ssl",
        "/etc/hosts",
        "/etc/resolv.conf",
        "/etc/nsswitch.conf",
        "/etc/ca-certificates",
    ):
        if Path(path).exists():
            command.extend(["--ro-bind", path, path])
    command.extend(
        [
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
            "--tmpfs",
            "/home",
            "--dir",
            home,
            "--overlay-src",
            str(runtime.profile),
            "--tmp-overlay",
            f"{home}/.{name}",
            "--ro-bind",
            str(runtime.program),
            f"/opt/{name}",
            "--dir",
            "/tmp/work",
            "--chdir",
            "/tmp/work",
        ]
    )
    env = {
        "HOME": home,
        "LANG": "C.UTF-8",
        "PATH": "/usr/bin:/bin",
        "TERM": "dumb",
        "DISABLE_AUTOUPDATER": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
        "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
        "CLAUDE_CODE_DISABLE_FAST_MODE": "1",
        "CODEX_SQLITE_HOME": "/tmp",
    }
    for key, value in env.items():
        command.extend(["--setenv", key, value])
    return [*command, "--", f"/opt/{name}", *args]


async def execute(runtime, name, args, text=""):
    """Return only exit status and bounded output. The caller owns the overall deadline."""
    meter = CURRENT.get()
    argv = _sandbox(runtime, name, args)
    argv, prefix, env = meter.wrap(argv) if meter else (argv, b"", {})
    process = await asyncio.create_subprocess_exec(
        *argv,
        env=env,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    async def bounded(stream):
        data = bytearray()
        while chunk := await stream.read(65536):
            data.extend(chunk)
            if len(data) > 4_194_304:
                raise Unavailable("Client output limit exceeded")
        return data.decode("utf-8", errors="surrogateescape" if meter else "strict")

    async def feed():
        try:
            process.stdin.write(prefix + text.encode())
            await process.stdin.drain()
        except BrokenPipeError, ConnectionResetError:
            pass
        finally:
            process.stdin.close()

    tasks = [
        asyncio.create_task(job)
        for job in (feed(), bounded(process.stdout), bounded(process.stderr))
    ]
    monitor = asyncio.create_task(meter.monitor(process.pid)) if meter else None
    try:
        _, stdout, stderr = await asyncio.gather(*tasks)
        return await process.wait(), stdout, stderr
    finally:
        if monitor:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await process.communicate()
