"""Share the original api module, including its globals and callable identities."""

import sys

from aieval import api as implementation

sys.modules[__name__] = implementation
