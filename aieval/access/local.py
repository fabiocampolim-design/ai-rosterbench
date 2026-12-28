"""Optional, explicitly started local runtime for the pinned AIEval Qwen release."""

import hashlib
import http.client
import socket
import subprocess
import tarfile
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from ..diagnostics import progress, status

PIN = {
    "llama.tar.gz": "62c807f09f4450e346cbd288115e13950ff49f4ff8ad6bf86650ed4eb7aa09e4",
    "model.gguf": "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
}
MODEL = "qwen2.5-0.5b-instruct"
HOST = "127.0.0.1"


@contextmanager
def local_server(base=Path(".cache/local")):
    status("local model server starting")
    with progress("local asset verification"):
        base = Path(base).resolve()
        # Reuse the Inspect pilot's release pins. Extract a fresh verified runtime.
        for name, expected in PIN.items():
            with (base / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError(f"Unexpected {name}")
    with progress("local model server"), tempfile.TemporaryDirectory(dir=base) as tmp:
        with tarfile.open(base / "llama.tar.gz") as archive:
            archive.extractall(tmp, filter="data")
        binary = Path(tmp) / "llama-b13638"
        with socket.socket() as s:
            s.bind((HOST, 0))
            port = s.getsockname()[1]
        args = [
            "nice",
            "-n",
            "12",
            str(binary / "llama-server"),
            "-m",
            str(base / "model.gguf"),
            "--host",
            HOST,
            "--port",
            str(port),
            "--alias",
            MODEL,
            "--no-webui",
            "-t",
            "2",
            "-tb",
            "2",
            "-c",
            "16384",
            "-np",
            "1",
            "--no-cache-prompt",
            "--seed",
            "2026",
        ]
        proc = subprocess.Popen(
            args,
            env={"PATH": "/usr/bin:/bin", "HOME": tmp, "LD_LIBRARY_PATH": str(binary)},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError("Local server exited")
                conn = http.client.HTTPConnection(HOST, port, timeout=1)
                try:
                    conn.request("GET", "/health")
                    if conn.getresponse().status == 200:
                        break
                except OSError:
                    pass
                finally:
                    conn.close()
                time.sleep(0.25)
            else:
                raise TimeoutError("Local server startup")
            status("local model server ready")
            yield port
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
