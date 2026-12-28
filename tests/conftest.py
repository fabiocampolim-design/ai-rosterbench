"""Prevent ordinary test code from reaching real external transports or the keyring."""

import socket
import sys
from ipaddress import ip_address

import pytest


@pytest.fixture
def expected_snapshot_warning(request):
    """Demand the precise retirement warning only in tests covering the old snapshot."""
    from pydantic_ai.exceptions import DeprecatedModelWarning

    params = getattr(getattr(request.node, "callspec", None), "params", {})
    if params.get("alias", "aieval-openai41") != "aieval-openai41":
        yield
        return
    # pytest re-emits unrelated warnings. Nothing is filtered in production.
    with pytest.warns(DeprecatedModelWarning, match=r"openai:gpt-4\.1-mini-2025-04-14.*2027-01-14"):
        yield


def _loopback(host):
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def guard_connect(method):
        def call(sock, address):
            if not isinstance(address, tuple) or not _loopback(address[0]):
                pytest.fail("Only numeric loopback connections are permitted in tests")
            return method(sock, address)

        return call

    lookup = socket.getaddrinfo

    def local_lookup(host, *args, **kwargs):
        if not _loopback(host):
            pytest.fail("External resolution is disabled in tests")
        return lookup(host, *args, **kwargs)

    def unavailable():
        pytest.fail("Use a synthetic desktop credential fixture")

    monkeypatch.setattr(socket.socket, "connect", guard_connect(socket.socket.connect))
    monkeypatch.setattr(socket.socket, "connect_ex", guard_connect(socket.socket.connect_ex))
    monkeypatch.setattr(socket, "getaddrinfo", local_lookup)
    if sys.platform == "linux":
        monkeypatch.setattr("secretstorage.dbus_init", unavailable)
    monkeypatch.setenv("PYDANTIC_AI_NO_BANNER", "1")
