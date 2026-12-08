"""Shared classification for provider quota and capacity errors."""

import re

_quota_signals = (
    "429", "RESOURCE_EXHAUSTED", "quota",
    "rate limit", "rate_limit", "rateLimitExceeded", "Too Many Requests",
    "503", "unavailable", "overloaded", "capacity", "high demand",
)


def is_quota_error(error: object) -> bool:
    error_text = str(error).lower()
    return any(
        bool(re.search(r"(?<!\d)429(?!\d)", error_text))
        if signal == "429"
        else signal.lower() in error_text
        for signal in _quota_signals
    )
