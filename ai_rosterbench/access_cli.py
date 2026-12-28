"""Share the original access_cli module, including its globals and callable identities."""

import sys

from aieval import access_cli as implementation

sys.modules[__name__] = implementation
