"""Optional Linux kernel TCP samples for one isolated, managed client process tree.

No proxy, packet payload, address, machine-wide fallback or login telemetry.
Samples can miss connections and are lower bounds, never request counts.
"""

import asyncio
import json
import os
import re
from contextvars import ContextVar
from pathlib import Path
from uuid import uuid4

CURRENT = ContextVar("aieval_client_measurement", default=None)
FIELDS = {
    "segs_in": "tcp_segments_in",
    "segs_out": "tcp_segments_out",
    "bytes_sent": "bytes_sent",
    "bytes_received": "bytes_received",
    "data_segs_in": "data_segments_in",
    "data_segs_out": "data_segments_out",
    "bytes_retrans": "bytes_retransmitted",
}
# The manager sees only a fixed launcher. Pass the already checked sandbox
# arguments over stdin, then leave the remaining bytes to the real client.
_BOOT = """import os,json
with os.fdopen(0,'rb',buffering=0,closefd=False) as source:
    argv=json.loads(source.readline())
if argv[0]!='/usr/bin/bwrap': raise SystemExit(125)
os.execve(argv[0],argv,{})
"""


class Samples:
    def __init__(self):
        self.sockets = {}
        self.count = 0
        self.unit = None
        self.status = "unavailable"

    def wrap(self, argv):
        run = Path("/run/user") / str(os.getuid())
        if not (run / "bus").is_socket() or not all(
            Path("/usr/bin", p).is_file() for p in ("ss", "systemd-run", "python3")
        ):
            return argv, b"", {}
        self.unit = "aieval-turn-" + uuid4().hex + ".scope"
        self.status = "no_samples"
        command = [
            "/usr/bin/systemd-run",
            "--user",
            "--scope",
            "--collect",
            "--quiet",
            "--unit=" + self.unit,
            "--",
            "/usr/bin/python3",
            "-I",
            "-S",
            "-c",
            _BOOT,
        ]
        return command, json.dumps(argv).encode() + b"\n", {"XDG_RUNTIME_DIR": str(run)}

    def observe(self, text, scope):
        self.count += 1
        for line in text.splitlines():
            parts = dict(word.split(":", 1) for word in line.split() if ":" in word)
            if parts.get("cgroup") != scope or not parts.get("sk"):
                continue
            high = self.sockets.setdefault(parts["sk"], {})
            for field in FIELDS:
                value = parts.get(field, "")
                if re.fullmatch("[0-9]{1,20}", value):
                    high[field] = max(high.get(field, 0), int(value))
        self.status = "sampled" if self.sockets else "no_observed_tcp"

    async def monitor(self, pid):
        if not self.unit:
            return
        try:
            while True:
                group = Path(f"/proc/{pid}/cgroup").read_text().strip().removeprefix("0::")
                if group.endswith("/" + self.unit) and re.fullmatch(r"/[a-zA-Z0-9./_@-]+", group):
                    proc = await asyncio.create_subprocess_exec(
                        "/usr/bin/ss",
                        "-ntiHeO",
                        "cgroup",
                        "=",
                        group,
                        stdin=asyncio.subprocess.DEVNULL,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.DEVNULL,
                        env={},
                    )
                    try:
                        data, _ = await proc.communicate()
                        if proc.returncode:
                            return
                        self.observe(data.decode(errors="replace"), group)
                    finally:
                        if proc.returncode is None:
                            try:
                                proc.kill()
                            except ProcessLookupError:
                                pass
                            await proc.wait()
                    await asyncio.sleep(0.10)
                else:
                    await asyncio.sleep(0.01)
        except OSError:
            return

    def report(self):
        totals = {
            key: sum(s.get(field, 0) for s in self.sockets.values()) if self.sockets else None
            for field, key in FIELDS.items()
        }
        return dict(
            method="linux-tcp-samples-v1",
            status=self.status,
            lower_bound=True,
            samples=self.count,
            observed_sockets=len(self.sockets),
            **totals,
        )
