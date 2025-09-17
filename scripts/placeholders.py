"""
Utility functions for handling placeholders like {{Order Number}}.

- extract_placeholders: returns all placeholders in text
- validate_placeholders: checks if placeholders conform to {{...}} pattern
- same_placeholders: ensures prediction preserves placeholders from gold
- assert_placeholders_intact: raises error if placeholders are lost/changed
"""

from __future__ import annotations
import re
from typing import Set

# Matches {{ ... }} placeholders; allows letters, numbers, spaces, dashes, underscores
PLACEHOLDER_RE = re.compile(r"\{\{[A-Za-z0-9 _\-]+\}\}")

def extract_placeholders(text: str) -> Set[str]:
    """Return a set of placeholders found in the given text."""
    return set(PLACEHOLDER_RE.findall(text or ""))

def validate_placeholders(text: str) -> bool:
    """
    Return True if all placeholders in 'text' conform to the {{...}} pattern.
    Returns True as well when there are no placeholders (no violation).
    """
    # If there are placeholders, each match is by definition valid due to the regex.
    # We keep this for symmetry and clarity.
    return True if not text else all(bool(m) for m in PLACEHOLDER_RE.findall(text))

def same_placeholders(pred: str, gold: str) -> bool:
    """Check if prediction preserves exactly the same placeholders as gold."""
    return extract_placeholders(pred) == extract_placeholders(gold)

def assert_placeholders_intact(pred: str, gold: str) -> None:
    """Raise ValueError if placeholders differ between prediction and gold."""
    if not same_placeholders(pred, gold):
        raise ValueError(
            f"Placeholder mismatch. "
            f"pred={extract_placeholders(pred)} gold={extract_placeholders(gold)}"
        )
