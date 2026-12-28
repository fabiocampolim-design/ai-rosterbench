"""Read one explicitly selected Secret Service reference. Adapted from aieval access/catalog.py."""

from contextlib import closing

from pydantic import SecretStr

from .errors import Unavailable
from .registry import Account


class CredentialManager:
    # Each installation selects one service label explicitly. Older labels
    # remain valid so migration never copies or silently rebinds credentials.
    def read(self, account: Account) -> SecretStr:
        ref = account.credential
        if not ref or ref.provider != account.provider:
            raise Unavailable("No matching credential reference")
        try:
            import secretstorage
        except ImportError as exc:
            raise Unavailable("This account needs Linux Secret Service support") from exc

        # Never try another account, service or login when the selected one fails.
        with closing(secretstorage.dbus_init()) as bus:
            if not secretstorage.check_service_availability(bus):
                raise Unavailable("Secret Service unavailable")
            entries = list(
                secretstorage.search_items(bus, {"service": ref.service, "username": ref.username})
            )
            if len(entries) != 1 or entries[0].is_locked():
                raise Unavailable("Missing, ambiguous or locked reference")
            value = entries[0].get_secret().decode("ascii")
            if not value or any(not 33 <= ord(ch) <= 126 for ch in value):
                raise Unavailable("Invalid credential entry")
            # Keep accidental console display or repr from exposing a credential.
            return SecretStr(value)
