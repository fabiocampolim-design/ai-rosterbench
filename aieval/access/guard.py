# SPDX-License-Identifier: Apache-2.0
"""Local adaptation of the original connector's text and route guards. No file attachments."""

import re

from .errors import Refused

# Text that looks like a credential: a PEM private key block, an "sk-" API key (the form several AI
# providers use), a GitHub token (ghp_), an AWS access key id (AKIA...), an "AIza" API key, a "gsk_" key.
CREDENTIAL_TEXT = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\bsk-[A-Za-z0-9_-]{20,}|\bghp_[A-Za-z0-9]{30,}|"
    r"\bAKIA[0-9A-Z]{16}\b|\bAIza[0-9A-Za-z_-]{30,}|\bgsk_[A-Za-z0-9]{30,}"
)


def check_text(text: str, what: str = "the question") -> None:
    """Refuse (exit 2) if `text` contains something that looks like a private key or an API token.

    `what` names the text in the message ("the question", "--system", a file path). Empty text passes.
    """
    # `text and ...` skips the regex for None or "", which can hold no credential.
    if text and CREDENTIAL_TEXT.search(text):
        raise Refused(
            f"refused: {what} holds something that looks like a private key or an API token."
        )
