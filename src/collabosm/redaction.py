"""Defense-in-depth redaction before runtime output enters local logs or tool context."""

import re

TOKENS = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{16,}|ya29\.[A-Za-z0-9._-]+)")


def redact(text: str) -> str:
    return TOKENS.sub('[REDACTED_CREDENTIAL]', text.replace('\x00', '').replace('\r', ''))
