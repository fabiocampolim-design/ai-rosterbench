"""Share the original campaign module, including its globals and callable identities."""

import sys

from aieval import campaign as implementation

sys.modules[__name__] = implementation
