"""Explicit catalog discovery, separate from inference and offline diagnostics."""

import json
import re
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import httpx2 as httpx

from ..diagnostics import operation
from .credentials import CredentialManager
from .errors import Refused, Unavailable
from .traffic import MAX_RESPONSE, Capture, check_body, diagnostics

URLS = {
    "openai": "https://api.openai.com/v1/models",
    "anthropic": "https://api.anthropic.com/v1/models",
    "google": "https://generativelanguage.googleapis.com/v1beta/models",
    "deepseek": "https://api.deepseek.com/models",
    "groq": "https://api.groq.com/openai/v1/models",
    "openrouter": "https://openrouter.ai/api/v1/models/user",
    "moonshotai": "https://api.moonshot.ai/v1/models",
    "mistral": "https://api.mistral.ai/v1/models",
}


def _models(client, provider, key):
    headers = {"Authorization": "Bearer " + key}
    if provider == "anthropic":
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    elif provider == "google":
        headers = {"x-goog-api-key": key}
    models = {}
    seen = set()
    params = {}
    for _ in range(100):
        response = client.get(
            URLS[provider], headers=headers, params=params, follow_redirects=False
        )
        if response.status_code != 200:
            raise Unavailable(f"http_{response.status_code}")
        data = response.json()
        google = provider == "google"
        for row in data["models" if google else "data"]:
            name = row["name"].removeprefix("models/") if google else row["id"]
            if not re.fullmatch(r"[A-Za-z0-9_./:@+~-]{1,256}", name) or key in name:
                raise Unavailable("invalid_model_id")
            if google and "generateContent" not in row.get("supportedGenerationMethods", []):
                continue
            models[name] = {}
            if provider == "openrouter":
                price = row.get("pricing", {})
                models[name] = {
                    k: str(price[k])
                    for k in ("prompt", "completion", "request")
                    if k in price and re.fullmatch(r"[0-9.eE+-]{1,32}", str(price[k]))
                }
        if google and data.get("nextPageToken"):
            field, cursor = "pageToken", data["nextPageToken"]
        elif data.get("has_more") and provider in ("anthropic", "openai"):
            field, cursor = (
                ("after_id" if provider == "anthropic" else "after"),
                data.get("last_id"),
            )
        elif data.get("has_more"):
            raise Unavailable("unsupported_paging")
        else:
            return models
        if not isinstance(cursor, str) or not cursor or cursor in seen:
            raise Unavailable("invalid_cursor")
        seen.add(cursor)
        params = {field: cursor}
    raise Unavailable("too_many_pages")


class _CatalogTransport:
    """One private record per GET. Never retain an auth header or a page cursor."""

    def __init__(self, client, folder, key, pages):
        self.client = client
        self.folder = folder / "catalog-audit"
        self.key = key
        self.pages = pages

    def get(self, url, *, headers, params, follow_redirects):
        if follow_redirects or url not in URLS.values():
            raise Refused("Unexpected catalog destination")
        self.folder.mkdir(parents=True, mode=0o700, exist_ok=True)
        self.client.cookies.clear()
        request = self.client.build_request(
            "GET", url, params=params, headers={**headers, "Accept-Encoding": "identity"}
        )
        identifier = sha256(uuid4().bytes).hexdigest()
        capture = Capture(self.folder, identifier)
        safe = {"accept-encoding": "identity"}
        if "anthropic-version" in headers:
            safe["anthropic-version"] = headers["anthropic-version"]
        capture.request("GET", url, safe, request.content)
        page = dict(
            id=identifier,
            query_sha256=sha256(request.url.query).hexdigest(),
            status=None,
            limits={},
        )
        self.pages.append(page)
        try:
            with closing(
                self.client.send(request, stream=True, follow_redirects=False)
            ) as response:
                page["status"] = response.status_code
                received = diagnostics(response.headers, self.key)
                page["limits"] = {k: v for k, v in received.items() if "ratelimit-" in k}
                body = bytearray()
                for block in response.iter_bytes():
                    if len(body) + len(block) > MAX_RESPONSE:
                        raise Unavailable("catalog_response_too_large")
                    body.extend(block)
                check_body(body, self.key)
                capture.response(response.status_code, received, bytes(body))
                return httpx.Response(response.status_code, content=bytes(body))
        finally:
            page["record_sha256"] = capture.record_catalog(page)


@operation(
    "live catalog check",
    summary=lambda r: dict(
        ok=r["status"] == "listed", pages=len(r["pages"]), listings=len(r["models"])
    ),
)
def inspect_account(account, folder):
    provider = account.provider.id
    if not account.credential or provider not in URLS:
        raise Refused("Use one account with a selected catalog binding")
    row = dict(
        provider=provider,
        checked=datetime.now(UTC).isoformat(),
        models={},
        pages=[],
        inference_capacity="unknown",
    )
    try:
        key = CredentialManager().read(account).get_secret_value()
        with httpx.Client(timeout=15, trust_env=False, follow_redirects=False) as client:
            transport = _CatalogTransport(client, folder, key, row["pages"])
            row["models"] = _models(transport, provider, key)
        row["status"] = "listed"
    except Unavailable as exc:
        row["status"] = str(exc)
    except Exception:
        row["status"] = "catalog_failed"
    return row


@operation(
    "live catalog refresh",
    summary=lambda r: dict(
        checked=len(r), failures=sum(v["status"] != "listed" for v in r.values())
    ),
)
def refresh(registry, folder: Path):
    """Only fixed HTTPS catalog URLs and explicitly selected account references."""
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    rows = {}
    for account in registry.accounts.values():
        if not account.credential or account.provider.id not in URLS:
            continue
        rows[account.id] = inspect_account(account, folder)
    with NamedTemporaryFile("w", dir=folder, delete=False) as f:
        json.dump(rows, f, indent=2)
    Path(f.name).replace(folder / "catalog.json")
    return rows
