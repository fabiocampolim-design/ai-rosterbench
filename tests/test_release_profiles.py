"""Offline profile and quotation contracts for a standalone installation."""

import asyncio
from datetime import UTC, datetime

import pytest

from aieval import access_cli
from aieval.access import Access, Refused, inventory, load_registry


@pytest.mark.parametrize("setting", ['desktop = "private-text"', "rates = 5", "[rates]\nx = 1"])
def test_profile_error_does_not_print_settings_or_paths(tmp_path, monkeypatch, capsys, setting):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "personal"
    folder.mkdir(mode=0o700)
    path = folder / "access.toml"
    path.touch(mode=0o600)
    path.write_text(setting)
    assert access_cli.main(["routes", "--json"]) == 1
    out, err = capsys.readouterr()
    assert not out and "access.toml" in err
    assert not any(marker in err for marker in (str(tmp_path), "private-text", "Traceback"))
    assert not (folder / "receipts.sqlite3").exists()


def test_private_profile_and_ledger_required_on_every_open(tmp_path):
    a = Access(tmp_path)
    tmp_path.chmod(0o755)
    with pytest.raises(Refused):
        a.ledger.open("test")
    with pytest.raises(Refused):
        Access(tmp_path)
    tmp_path.chmod(0o700)
    a.ledger.open("test")
    a.ledger.path.chmod(0o644)
    with pytest.raises(Refused):
        a.ledger.balances()
    path = tmp_path / "access.toml"
    path.touch()
    path.chmod(0o644)
    with pytest.raises(Refused):
        Access(tmp_path)


def test_quotation_identifies_price_and_refuses_zero_paid_rate(tmp_path):
    today = datetime.now(UTC).date().isoformat()
    source = "https://example.org/price"

    def quote(rate):
        window = dict(per_mtok=rate, valid_from=today, valid_until=today, source=source)
        registry = load_registry(desktop={"groq": "rosterbench"}, rates={"aieval-groq20": window})
        a = Access(tmp_path, registry=registry)
        request = a.request("aieval-groq20", "fixture", max_tokens=10)
        return asyncio.run(a.prepare(request, budget="test", operation="quote"))

    report = quote([1, 3]).summary()
    assert report["rate_usd_per_million"] == [1, 3]
    assert report["rate_source"] == source and report["rate_valid_until"] == today
    with pytest.raises(ValueError):
        quote([0, 0])


@pytest.mark.parametrize("name", ["gemini", "opencode"])
def test_optional_inventory_uses_path_without_running_a_client(tmp_path, monkeypatch, name):
    path = tmp_path / name
    path.touch(mode=0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert inventory.client_path(name) == path
    assert inventory.client_path("unrecognized") is None


def test_tty_escapes_control_characters_but_pipes_keep_exact_text(monkeypatch, capsys):
    import sys

    sample = "é\ttext\n\x1b\r"
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    access_cli.print_answer(sample)
    assert capsys.readouterr().out == "é\ttext\n\\x1b\\r\n"
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    access_cli.print_answer(sample)
    assert capsys.readouterr().out == sample + "\n"


def test_interrupt_uses_exit_status_instead_of_traceback(monkeypatch, capsys):
    from ai_rosterbench.cli import main
    from aieval import cli

    def cancel(*args, **kw):
        raise KeyboardInterrupt()

    monkeypatch.setattr(cli, "main", cancel)
    try:
        result = main(["bench", "list"])
    except KeyboardInterrupt:
        pytest.fail("Unhandled signal")
    assert result == 130
    assert "Interrupted" in capsys.readouterr().err


def test_cached_asset_progress_goes_to_stderr(tmp_path, monkeypatch, capsys):
    from hashlib import sha256

    from aieval import assets, cli

    monkeypatch.setattr(assets, "DATA", tmp_path)
    monkeypatch.setattr(assets, "SOURCES", {"fixture": {"sha256": sha256(b"").hexdigest()}})
    (tmp_path / "fixture").touch()
    assert cli.main(["fetch"]) == 0
    out, err = capsys.readouterr()
    assert not out and "verified" in err


def test_sealed_metadata_is_private_utf8_and_never_replaced(tmp_path):
    from aieval import runner

    path = tmp_path / "complete.json"
    runner.write_metadata(path, {"marker": "é"})
    assert path.read_bytes() == '{"marker":"é"}\n'.encode()
    assert not path.stat().st_mode & 0o077
    with pytest.raises(FileExistsError):
        runner.write_metadata(path, {"marker": "other"})
    assert path.read_bytes() == '{"marker":"é"}\n'.encode()
    assert list(tmp_path.iterdir()) == [path]
