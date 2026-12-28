"""Append-only, ordered attempts with an explicit completion seal."""

import fcntl
import hashlib
import json
import os
import platform
import random
import tempfile
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from . import diagnostics
from .assets import PINS, ROOT, SOURCES
from .evidence import decode, validate_cost, validate_trial


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def write_metadata(path, value):
    """Make complete UTF-8 metadata visible in one step without replacing prior evidence."""
    # A temporary file on the same filesystem makes link() atomic. If a
    # concurrent writer wins, FileExistsError leaves its record untouched.
    with tempfile.NamedTemporaryFile(dir=path.parent) as pending:
        pending.write((encode(value) + "\n").encode("utf-8"))
        pending.flush()
        os.fsync(pending.fileno())
        os.link(pending.name, path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def digest(x):
    return hashlib.sha256(encode(x).encode()).hexdigest()


def select(suite, limit, seed, *, exclude=(), shuffle=False):
    if shuffle or exclude:
        skipped = set(exclude)
        if len(skipped) != len(exclude) or skipped - {c.id for c in suite.cases}:
            raise ValueError("Expected distinct known exclusions")
        eligible = [c for c in suite.cases if c.id not in skipped]
        size = len(eligible) if limit is None else limit
        if not 1 <= size <= len(eligible):
            raise ValueError("Too few eligible cases")
        return random.Random(seed).sample(eligible, size)
    if limit is None:
        return suite.cases
    if not 1 <= limit <= len(suite.cases):
        raise ValueError("limit outside suite")
    return random.Random(seed).sample(suite.cases, limit)


def submissions(path, cases, trials):
    return parse_submissions(path.read_bytes(), cases, trials)


def parse_submissions(data, cases, trials):
    """Parse the exact bytes pinned by the caller. Only CR and LF delimit records."""
    records = {}
    for number, line in enumerate(data.splitlines(), 1):
        line = line.decode("utf-8")
        row = decode(line)
        validate_cost(row)
        if not {"id", "trial"} <= row.keys():
            raise ValueError("missing prediction ID or trial")
        k = row.pop("id"), row.pop("trial")
        if not isinstance(k[0], str) or type(k[1]) is not int or k in records:
            raise ValueError(f"invalid or duplicate prediction on line {number}")
        if set(row) - {"output", "cost", "usage"} or not isinstance(row.get("output"), (str, list)):
            raise ValueError("invalid response schema")
        records[k] = row
    if set(records) != {(c.id, t) for c in cases for t in range(trials)}:
        raise ValueError("missing or extra predictions")
    return records


def fingerprint():
    """Grade and trial semantics. The full dependency lock is recorded separately."""
    modules = ("assets", "catalog", "tau", "runner", "sandbox", "evidence", "stats", "participants")
    files = [ROOT / "aieval" / f"{name}.py" for name in modules]
    return digest({f.name: f.read_text(encoding="utf-8") for f in files})


def plan(suite, participant, cases, trials, seed, settings):
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be positive")
    return dict(
        format=1,
        suite=suite.name,
        total=len(suite.cases),
        participant=participant,
        settings=settings,
        trials=trials,
        seed=seed,
        ids=[c.id for c in cases],
        cases=digest([vars(c) for c in cases]),
        sources=SOURCES,
        implementation=fingerprint(),
        lock_sha256=hashlib.sha256((PINS / "uv.lock").read_bytes()).hexdigest(),
        python=platform.python_version(),
        packages={
            n: version(n) for n in ("langdetect", "nltk", "pydantic", "immutabledict", "absl-py")
        },
    )


class ParticipantFailure(Exception):
    """Sanitized partial receipt links from the managed adapter."""

    def __init__(self, category, usage):
        super().__init__(category)
        self.category = category
        self.usage = usage


def attempt(suite, fn, c, t):
    start = time.monotonic()
    row = {"id": c.id, "trial": t, "status": "participant_error"}
    try:
        answer = fn(c, t)
        if not isinstance(answer, dict) or not isinstance(answer.get("output"), (str, list)):
            raise ValueError("invalid participant output")
        validate_cost(answer)
        encode(answer)
        row["answer"] = answer
        row["status"] = "grader_error"
        grade = suite.grade(c, answer["output"])
        if type(grade.get("pass")) is not bool:
            raise ValueError("grader must return a Boolean pass")
        encode(grade)
        row.update(status="scored", grade=grade)
    except ParticipantFailure as exc:
        row.update(error=exc.category, answer={"usage": exc.usage})
    except Exception as exc:
        # Avoid recording credentials or request bodies from transport exceptions.
        row["error"] = type(exc).__name__
    row["elapsed_s"] = time.monotonic() - start
    return row


def slots(p):
    return [(i, t) for i in p["ids"] for t in range(p["trials"])]


def records(path, p):
    expected = slots(p)
    rows = []
    prev = digest(p)
    with (path / "records.jsonl").open(encoding="utf-8") as file:
        for line in file:
            if not line.endswith("\n"):
                raise ValueError("incomplete record line")
            row = decode(line)
            validate_trial(row)
            if len(rows) >= len(expected) or (row["id"], row["trial"]) != expected[len(rows)]:
                raise ValueError("unexpected case or trial")
            seal = row.pop("seal", None)
            prev = digest([prev, row])
            if prev != seal:
                raise ValueError("record checksum mismatch")
            rows.append(row)
    return rows, prev


@diagnostics.operation("offline sealed run", summary=lambda data: dict(records=len(data[1])))
def read(path):
    if not (path / "complete.json").is_file():
        raise ValueError("incomplete run")
    p = decode((path / "manifest.json").read_text(encoding="utf-8"))
    rows, seal = records(path, p)
    if decode((path / "complete.json").read_text(encoding="utf-8")) != seal or len(rows) != len(
        slots(p)
    ):
        raise ValueError("incomplete or corrupt records")
    return p, rows


@diagnostics.operation("benchmark run")
def run(path, suite, participant, fn, **options):
    for _ in stream_attempts(path, suite, participant, fn, **options):
        pass
    return read(Path(path))


def stream_attempts(
    path,
    suite,
    participant,
    fn,
    *,
    trials=1,
    limit=None,
    seed=0,
    settings=None,
    resume=False,
    progress=None,
    exclude=(),
    shuffle=False,
):
    """Yield readiness under the lock, then each durable attempt. Exhaust to seal."""
    cases = select(suite, limit, seed, exclude=exclude, shuffle=shuffle)
    p = plan(suite, participant, cases, trials, seed, settings or {})
    target = Path(path)
    manifest = target / "manifest.json"
    log = target / "records.jsonl"
    inflight = target / "inflight.json"
    external = p["settings"].get("mode") in ("model", "agent", "local", "managed", "rehearsal")
    if resume and (external or inflight.exists()):
        raise ValueError("cannot resume external work, reconcile any unfinished attempt")
    if not resume:
        target.mkdir(parents=True, mode=0o700)
        p["started"] = datetime.now(UTC).isoformat()
        write_metadata(manifest, p)
        log.touch(mode=0o600)
    elif not manifest.is_file() or not log.is_file() or (target / "complete.json").exists():
        raise ValueError("resume requires an unfinished run")
    mode = p["settings"].get("mode")
    label = (
        {
            "archive": "offline replay",
            "control": "offline control",
            "score": "offline scoring",
            "managed": "managed live run",
            "local": "local live run",
            "rehearsal": "simulated rehearsal",
            "model": "model callback",
            "agent": "agent callback",
        }.get(mode, "benchmark")
        if type(mode) is str
        else "benchmark"
    )
    with log.open("r+", encoding="utf-8") as stream, diagnostics.progress(label) as counts:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            stored = decode(manifest.read_text(encoding="utf-8"))
            if stored != {**p, "started": stored["started"]} or (target / "complete.json").exists():
                raise ValueError("resume plan differs or already sealed")
            p = stored
        previous, seal = records(target, p)
        stream.seek(0, os.SEEK_END)
        index = {c.id: c for c in cases}
        ordered = slots(p)
        counts.update(
            assigned=len(ordered),
            trials=trials,
            resumed=len(previous),
            scored=sum(r["status"] == "scored" for r in previous),
            errors=sum(r["status"] != "scored" for r in previous),
            not_attempted=0,
        )
        diagnostics.status(
            f"{label} ready", assigned=len(ordered), trials=trials, resumed=len(previous)
        )
        yield None
        for n, (i, t) in enumerate(ordered[len(previous) :], len(previous) + 1):
            if external:
                with inflight.open("x", encoding="utf-8") as pending:
                    pending.write(encode(dict(id=i, trial=t, previous=seal)) + "\n")
                    pending.flush()
                    os.fsync(pending.fileno())
            row = attempt(suite, fn, index[i], t)
            seal = digest([seal, row])
            stream.write(encode(dict(row, seal=seal)) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            if external:
                inflight.unlink()
            if row["status"] == "scored":
                counts["scored"] += 1
            elif row.get("error") == "not_attempted":
                counts["not_attempted"] += 1
            else:
                counts["errors"] += 1
                diagnostics.status("warning unscored attempt", position=n, errors=counts["errors"])
            if n % 100 == 0:
                diagnostics.status(f"{label} progress", recorded=n, assigned=len(ordered))
            if progress:
                progress(n, len(ordered), row)
            yield row
        write_metadata(target / "complete.json", seal)
