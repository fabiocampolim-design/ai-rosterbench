"""Share the original stats module, including its globals and callable identities."""

import sys

from aieval import stats as implementation

sys.modules[__name__] = implementation
