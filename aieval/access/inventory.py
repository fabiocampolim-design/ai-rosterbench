"""Snapshot request field names and command switches. No remote content is executed."""

import ast
import asyncio
import html
import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import distribution
from pathlib import Path

from ..diagnostics import operation, status
from .registry import ROOT

FILE = ROOT / "data/options-v1.json"
SOURCES = {
    "anthropic": "https://raw.githubusercontent.com/anthropics/anthropic-sdk-python/main/src/anthropic/types/message_create_params.py",
    "google": "https://generativelanguage.googleapis.com/$discovery/rest?version=v1beta",
    "groq": "https://raw.githubusercontent.com/groq/groq-python/main/src/groq/types/chat/completion_create_params.py",
    "mistral": "https://raw.githubusercontent.com/mistralai/client-python/main/src/mistralai/client/models/chatcompletionrequest.py",
    "openrouter": "https://openrouter.ai/openapi.json",
    "deepseek": "https://api-docs.deepseek.com/api/create-chat-completion/",
    "moonshotai": "https://platform.kimi.ai/docs/api/chat",
}
BASES = {
    "openai": "ResponseCreateParamsBase",
    "anthropic": "MessageCreateParamsBase",
    "groq": "CompletionCreateParamsBase",
    "mistral": "ChatCompletionRequestTypedDict",
}


def read_inventory():
    return json.loads(FILE.read_text())


def fields(name, text):
    if name in BASES:
        cls = next(
            c for c in ast.parse(text).body if isinstance(c, ast.ClassDef) and c.name == BASES[name]
        )
        result = {
            v.target.id: ast.unparse(v.annotation) for v in cls.body if isinstance(v, ast.AnnAssign)
        }
        result["stream"] = "bool"
        return result
    if name in ("google", "openrouter"):
        obj = json.loads(text)
        if name == "google":
            props = dict(obj["schemas"]["GenerateContentRequest"]["properties"])
            props.update(
                {
                    "generationConfig." + k: v
                    for k, v in obj["schemas"]["GenerationConfig"]["properties"].items()
                }
            )
        else:
            props = obj["components"]["schemas"]["ChatRequest"]["properties"]
        return {k: v.get("type", v.get("$ref", "union")) for k, v in props.items()}
    if name == "deepseek":
        # The page mixes request, nested and response fields. Keep all request
        # tokens through the response boundary, including nested property names.
        names = re.findall(
            r'<strong class="openapi-schema__property[^"]*">(?:<p>)?([a-z_]+)<', text
        )
    else:
        names = re.findall(r'data-component-part="field-name">([a-z_]+)<', text)
    return {k: "documentation field" for k in names[: names.index("id")]}


CLIENTS = ("claude", "codex", "agy", "kimi", "qwen", "gemini", "opencode")


def client_path(name):
    """Discovery only. A program on PATH grants no managed access."""
    path = shutil.which(name) if name in CLIENTS else None
    return Path(path).resolve(strict=True) if path else None


def client_help(name):
    if name not in CLIENTS:
        raise ValueError("Unrecognized client")
    path = client_path(name)
    if not path:
        raise FileNotFoundError(name)
    binary = Path(path).resolve(strict=True)
    script = name in ("qwen", "gemini")
    target = "/opt/" + name
    # Give --help a fresh writable home with no login, project files or network.
    cmd = ["/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--clearenv"]
    for folder in ("/usr", "/bin", "/lib", "/lib64"):
        if Path(folder).exists():
            cmd += ["--ro-bind", folder, folder]
    cmd += [
        "--ro-bind",
        str(binary.parent if script else binary),
        target,
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--tmpfs",
        "/home",
        "--dir",
        "/home/check",
        "--setenv",
        "HOME",
        "/home/check",
        "--setenv",
        "PATH",
        "/usr/bin:/bin",
        "--setenv",
        "NO_COLOR",
        "1",
        "--setenv",
        "LANG",
        "C.UTF-8",
        "--chdir",
        "/home/check",
        "--",
        target + "/" + binary.name if script else target,
    ]

    def get(*args):
        result = subprocess.run(
            [*cmd, *args], capture_output=True, text=True, timeout=15, check=True
        )
        return result.stdout or result.stderr

    subcommands = {"codex": ["exec"], "opencode": ["run"]}.get(name, [])
    text = get(*subcommands, "--help")
    flags = {}
    for line in text.splitlines():
        if re.match(r"^ {1,8}-", line):
            for flag in re.findall(
                r"--[a-z][a-zA-Z0-9-]+", line.split("  ", 1)[-1].lstrip().split("  ", 1)[0]
            ):
                flags[flag] = "CLI switch"
    if "--model" not in flags or (name in ("codex", "claude") and "--effort" not in flags):
        raise ValueError("Unexpected CLI help format")
    return dict(
        source=" ".join([name, *subcommands, "--help"]),
        version=get("--version").strip()
        if "--version" in flags or name == "opencode"
        else "not reported",
        fields=flags,
        sha256=sha256(text.encode()).hexdigest(),
    )


def local_help():
    import tarfile
    import tempfile

    from .local import PIN

    release = Path(".cache/local/llama.tar.gz")
    if sha256(release.read_bytes()).hexdigest() != PIN[release.name]:
        raise ValueError("Local release changed")
    with tempfile.TemporaryDirectory(dir=release.parent) as tmp:
        with tarfile.open(release) as archive:
            archive.extractall(tmp, filter="data")
        binary = (Path(tmp) / "llama-b13638").resolve()
        cmd = ["/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--clearenv"]
        for folder in ("/usr", "/bin", "/lib", "/lib64"):
            if Path(folder).exists():
                cmd += ["--ro-bind", folder, folder]
        cmd += [
            "--ro-bind",
            str(binary),
            "/opt/llama",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--setenv",
            "HOME",
            "/tmp",
            "--setenv",
            "LD_LIBRARY_PATH",
            "/opt/llama",
            "--chdir",
            "/tmp",
            "--",
            "/opt/llama/llama-server",
            "--help",
        ]
        text = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=20).stdout
    fields = {}
    for line in text.splitlines():
        if line.startswith("-"):
            for k in re.findall(r"--[a-zA-Z0-9-]+", re.split(r" {3,}(?=[a-z])", line)[0]):
                fields[k] = "server flag"
    if "--threads" not in fields:
        raise ValueError("Unexpected local help")
    return dict(
        source="llama-server --help",
        version="b13638",
        fields=fields,
        sha256=sha256(text.encode()).hexdigest(),
    )


async def _public_schema(source):
    import httpx2

    # A per-read timeout alone is insufficient for a slow stream.
    async with (
        asyncio.timeout(20),
        httpx2.AsyncClient(trust_env=False, timeout=12, follow_redirects=False) as client,
        client.stream("GET", source) as response,
    ):
        response.raise_for_status()
        result = bytearray()
        async for block in response.aiter_bytes():
            result.extend(block)
            if len(result) > 12 * 1024 * 1024:
                raise ValueError("Reference document too large")
        return result.decode("utf-8")


def observe(name, cache=None):
    if name == "local":
        return local_help()
    if name in CLIENTS:
        return client_help(name)
    if name == "openai":
        d = distribution("openai")
        source = "openai/types/responses/response_create_params.py"
        text = d.locate_file(source).read_text()
        version = d.version
    else:
        source = SOURCES[name]
        version = "public"
        if cache:
            text = (cache / name).read_text()
        else:
            text = asyncio.run(_public_schema(source))
    parameters = fields(name, text)
    if name in ("google", "openrouter"):
        text = json.dumps(json.loads(text), sort_keys=True)
    if name in ("deepseek", "moonshotai"):
        # Dynamic documentation embeds per-response scripts. Retain normalized
        # visible wording as well as the separately parsed field names.
        text = re.sub(r"<(script|style|template)\b[^>]*>.*?</\1>", " ", text, flags=re.S | re.I)
        text = " ".join(re.findall(r"\w+|[^\w\s]", html.unescape(re.sub(r"<[^>]*>", " ", text))))
    if "model" not in parameters or len(parameters) < 8:
        raise ValueError("Incomplete source")
    return dict(
        source=source, version=version, fields=parameters, sha256=sha256(text.encode()).hexdigest()
    )


@operation(
    "configuration drift",
    summary=lambda r: dict(
        sources=len(r),
        review=sum(v["status"] == "review" for v in r.values()),
        unavailable=sum(v["status"] == "unavailable" for v in r.values()),
    ),
)
def drift(online=False):
    """Compare against reviewed evidence. Never enable new fields automatically."""
    status("live inventory check" if online else "offline inventory check")
    baseline = read_inventory()

    def inspect(name):
        before = baseline["surfaces"][name]
        if name in SOURCES and not online:
            return dict(status="offline")
        try:
            after = observe(name)
        except Exception:
            return dict(status="unavailable")
        x, y = before["fields"], after["fields"]
        return dict(
            status="unchanged" if after == before else "review",
            source_changed=before["sha256"] != after["sha256"],
            added=sorted(y.keys() - x.keys()),
            removed=sorted(x.keys() - y.keys()),
            changed=sorted(k for k in x.keys() & y.keys() if x[k] != y[k]),
            version=after["version"],
        )

    with ThreadPoolExecutor(max_workers=5) as workers:
        keys = list(baseline["surfaces"])
        return dict(zip(keys, workers.map(inspect, keys), strict=True))
