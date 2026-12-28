"""Guarded Linux execution for trusted HumanEval experiments. Not a hostile-code grader."""

import shutil
import subprocess
import tempfile

from .assets import DATA


def grade(case, output):
    if not shutil.which("bwrap") or not shutil.which("prlimit"):
        raise RuntimeError("bubblewrap and prlimit required")
    program = (
        case.prompt + output + "\n" + case.key["test"] + "\ncheck(" + case.key["entry_point"] + ")"
    )
    # A candidate that only exits zero must not count as passing.
    worker = """import sys, os
source=sys.stdin.read()
fd=os.dup(1)
os.dup2(os.open("/dev/null",os.O_WRONLY),1)
def write(_,v,w=os.write): w(fd,v)
write(1,b'R')
try:
    exec(compile(source,'<candidate>','exec'),{})
except BaseException:
    write(1,b'F')
else:
    write(1,b'P')
"""
    cmd = [
        "bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--symlink",
        "usr/bin",
        "/bin",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--chdir",
        "/tmp",
        "--cap-drop",
        "ALL",
        "/usr/bin/prlimit",
        "--as=402653184",
        "--cpu=3",
        "--fsize=16",
        "--nproc=1",
        "--nofile=32",
        "--core=0",
        "--",
        "/usr/bin/python3",
        "-I",
        "-B",
        "-S",
        "-c",
        worker,
    ]
    try:
        with tempfile.TemporaryFile(dir=DATA) as signal:
            r = subprocess.run(
                cmd, input=program.encode(), timeout=5, stdout=signal, stderr=subprocess.DEVNULL
            )
            signal.seek(0)
            status = signal.read(16)
    except subprocess.TimeoutExpired:
        return {"pass": False, "outcome": "timeout"}
    if not status.startswith(b"R"):
        raise RuntimeError("sandbox startup failed")
    passed = status == b"RP" and r.returncode == 0
    return {
        "pass": passed,
        "outcome": "passed" if passed else "failed" if status == b"RF" else "aborted",
    }
