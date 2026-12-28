"""Expose the existing connector under both names without duplicating its types."""

import sys
from importlib import import_module
from pkgutil import iter_modules

from aieval import access

# Direct module execution uses the managed CLI, exactly like the legacy name.
if __name__ == "__main__":
    from aieval.access_cli import main

    raise SystemExit(main(prog="python -m ai_rosterbench.access"))

# Python normally loads the same file twice under two package names. That
# would create two sets of exception classes, Pydantic models and state.
# Register the connector's own modules once. Never import the CLI launcher,
# which processes arguments and exits when executed.
for module in iter_modules(access.__path__):
    if module.name != "__main__":
        sys.modules[f"{__name__}.{module.name}"] = import_module(f"aieval.access.{module.name}")

sys.modules[__name__] = access
