"""Content identity for the connector source as installed, independent of Git or cwd."""

import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]


def connector_digest(package=PACKAGE):
    paths = [*package.joinpath("access").glob("*.py")]
    paths.extend(
        package / name
        for name in (
            "__init__.py",
            "access_cli.py",
            "config_cli.py",
            "diagnostics.py",
            "evidence.py",
        )
    )
    hashes = {p.relative_to(package).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths}
    return sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


# Record the loaded release even if the checkout is subsequently edited.
CONNECTOR_SHA256 = connector_digest()
VERSIONS = tuple(
    (key, version(key)) for key in ("pydantic", "pydantic-ai-slim", "openai", "httpx2")
)
