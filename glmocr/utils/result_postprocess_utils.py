"""Result post-processing utilities."""

import re
from typing import Optional
from collections import Counter
from itertools import groupby


def find_consecutive_repeat(
    s: str, min_unit_len: int = 10, min_repeats: int = 10
) -> Optional[str]:
    """Find and remove consecutive repeated patterns.

    Args:
        s: Input string to check for repeats.
        min_unit_len: Minimum length of the repeating unit.
        min_repeats: Minimum number of repetitions to detect.

    Returns:
        String with repeats removed, or None if no repeats found.
    """
    n = len(s)
    if n < min_unit_len * min_repeats:
        return None

    # Dynamically calculate max_unit_len
    max_unit_len = n // min_repeats
    if max_unit_len < min_unit_len:
        return None

    # Use DOTALL mode to match newlines
    pattern = re.compile(
        r"(.{"
        + str(min_unit_len)
        + ","
        + str(max_unit_len)
        + r"}?)\1{"
        + str(min_repeats - 1)
        + ",}",
        re.DOTALL,
    )
    cleaned, count = pattern.subn(r"\1", s)
    return cleaned if count else None


def clean_repeated_content(
    content: str,
    min_len: int = 10,
    min_repeats: int = 10,
    line_threshold: int = 10,
) -> str:
    """Remove repeated content (both consecutive and line-level).

    Args:
        content: Input content string.
        min_len: Minimum length of repeating pattern.
        min_repeats: Minimum number of repetitions.
        line_threshold: Threshold for line-level repeat detection.

    Returns:
        Content with repeated parts removed.
    """
    stripped_content = content.strip()
    if not stripped_content:
        return content

    # 1. Consecutive repeat detection (supports multi-line patterns)
    if len(stripped_content) > min_len * min_repeats:
        result = find_consecutive_repeat(
            stripped_content, min_unit_len=min_len, min_repeats=min_repeats
        )
        if result is not None:
            return result

    # 2. Line-level repeat detection
    original_lines = content.split("\n")
    lines = [line.strip() for line in original_lines if line.strip()]
    total_lines = len(lines)
    if total_lines >= line_threshold and lines:
        common, count = Counter(lines).most_common(1)[0]
        if count >= line_threshold and (count / total_lines) >= 0.8:
            # Count non-empty lines as before, but drop only the repeated span.
            indices = (i for i, line in enumerate(original_lines) if line.strip())
            kept = []
            start = 0
            for text, run in groupby(indices, key=lambda i: original_lines[i].strip()):
                if text == common:
                    positions = list(run)
                    if len(positions) >= 3:
                        kept.extend(original_lines[start : positions[0] + 1])
                        start = positions[-1] + 1
            kept.extend(original_lines[start:])
            return "\n".join(kept)
    return content


def clean_formula_number(number_content: str) -> str:
    """Clean up formula number by removing parentheses.

    Args:
        number_content: Raw formula number string, e.g., "(1)", "（2.1）", "3"

    Returns:
        Cleaned number string, e.g., "1", "2.1", "3"
    """
    number_clean = number_content.strip()
    if number_clean.startswith("(") and number_clean.endswith(")"):
        number_clean = number_clean[1:-1]
    elif number_clean.startswith("（") and number_clean.endswith("）"):
        number_clean = number_clean[1:-1]
    return number_clean


def normalize_inline_formula(content: str) -> str:
    """Normalize inline formula spacing.

    ``$ x $`` → ``$x$``, and ensure a space between surrounding text
    and the ``$...$`` delimiter.
    """
    INLINE_FORMULA_RE = re.compile(r"(?<!\$)\$\s*((?:[^$\\]|\\.)+?)\s*\$(?!\$)")
    if "$" not in content:
        return content

    parts: list = []
    last_end = 0

    for m in INLINE_FORMULA_RE.finditer(content):
        formula = m.group(1).strip()
        if not formula:
            continue

        start, end = m.start(), m.end()
        before = content[last_end:start]

        if before and before[-1].isalnum():
            before += " "

        parts.append(before)
        parts.append(f"${formula}$")

        if end < len(content) and content[end].isalnum():
            parts.append(" ")

        last_end = end

    if not parts:
        return content

    parts.append(content[last_end:])
    return "".join(parts)
