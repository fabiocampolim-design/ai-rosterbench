# SPDX-License-Identifier: Apache-2.0
"""Connector exceptions for preflight and account failures."""


class AccessError(ValueError):
    """Base error for a rejected configuration or request."""


class Refused(AccessError):
    """The selected settings or authorization do not allow a send."""


class Unavailable(AccessError):
    """The selected credential reference is missing, ambiguous or locked."""
