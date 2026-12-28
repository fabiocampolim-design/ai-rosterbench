"""Only fetch() accesses the network. Never import code directly from a mutable cache."""

import hashlib
import json
import os
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUNDLED = Path(__file__).resolve().parent / "_pins"
PINS = BUNDLED if BUNDLED.is_dir() else ROOT
DATA = (Path.cwd() if PINS == BUNDLED else ROOT) / "data"
SOURCES = json.loads((PINS / "sources.json").read_text(encoding="utf-8"))


def checked(path, digest):
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"checksum mismatch: {path}")
    return path


def asset(name):
    path = DATA / name
    if not path.is_file():
        raise ValueError(f"Missing {name}. Review rosterbench bench fetch before downloading.")
    return checked(path, SOURCES[name]["sha256"])


def fetch():
    DATA.mkdir(exist_ok=True)
    for name, meta in SOURCES.items():
        p = DATA / name
        if not p.exists():
            with urllib.request.urlopen(meta["url"], timeout=90) as r:
                body = r.read(meta["size"] + 1)
            if len(body) != meta["size"] or hashlib.sha256(body).hexdigest() != meta["sha256"]:
                raise ValueError(f"download checksum mismatch: {name}")
            with tempfile.NamedTemporaryFile(dir=DATA, delete=False) as f:
                f.write(body)
            os.replace(f.name, p)
        asset(name)
        print("AI RosterBench | verified", name, file=sys.stderr, flush=True)


@cache
def runtime(which):
    # Retain this private directory for the lifetime of the imported modules.
    tmp = tempfile.TemporaryDirectory(dir=DATA)
    base = Path(tmp.name)
    if which == "tau":
        with tarfile.open(asset("tau-env.tar.gz")) as t:
            t.extractall(base, filter="data")
        root = next(base.iterdir())
        with tarfile.open(asset("tau.tar.gz")) as t:
            for m in t:
                if "/historical_trajectories/" in m.name and m.name.endswith(".json"):
                    (root / Path(m.name).name).write_bytes(t.extractfile(m).read())
        # Upstream imports a provider even in human mode. Disable all remote I/O there.
        path = root / "tau_bench/envs/user.py"
        path.write_text(
            path.read_text().replace(
                "from litellm import completion",
                'def completion(**kwargs): raise RuntimeError("disabled transport")',
            )
        )
    elif which == "ifeval":
        root = base
        package = root / "instruction_following_eval"
        package.mkdir()
        (package / "__init__.py").touch()
        for f in (
            "evaluation_lib.py",
            "instructions_registry.py",
            "instructions.py",
            "instructions_util.py",
        ):
            (package / f).write_bytes(asset(f).read_bytes())
        with zipfile.ZipFile(asset("punkt_tab.zip")) as z:
            for name in z.namelist():
                if name.startswith("punkt_tab/english/"):
                    z.extract(name, root / "tokenizers")
        for p in root.rglob("*"):
            p.chmod(0o700 if p.is_dir() else 0o600)
        import nltk
        from langdetect import DetectorFactory

        nltk.data.path[:] = [str(root)]
        DetectorFactory.seed = 0
    else:
        raise ValueError(which)
    sys.path.insert(0, str(root))
    return root, tmp
