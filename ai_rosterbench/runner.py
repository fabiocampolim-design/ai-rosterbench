"""Share the original runner module, including its globals and callable identities."""

import sys

from aieval import runner as implementation

sys.modules[__name__] = implementation
