"""Strip Markdown backslash escapes from Fetch API page text.

DeepSeek's HTML-to-Markdown conversion escapes literal punctuation (``\\#``, ``\\-``, ``\\*`` …) so that a
renderer would not read it as syntax. The text goes to a model, not a renderer, so the escapes are only noise.
Fenced code blocks and inline code spans are left untouched, because a backslash there is literal (regexes,
Windows paths). Indented code blocks cannot be told apart from indented list text and are unescaped like prose.
"""

from __future__ import annotations

import re

# CommonMark: a backslash before any ASCII punctuation character is an escape.
_PUNCTUATION = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")
_BACKTICKS = re.compile(r"`+")
_SPECIAL = re.compile(r"[\\`]")


def unescape_markdown(text: str) -> str:
    if "\\" not in text:
        return text
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    fence = ""  # the opening fence while inside a fenced code block
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        match = _FENCE.match(line)
        if fence:
            if match and _closes(match.group(1), fence) and not line[match.end() :].strip():
                fence = ""
            out.append(line)
            i += 1
        elif _opens_fence(match, line):
            fence = match.group(1)  # type: ignore[union-attr]
            out.append(line)
            i += 1
        elif not line.strip():
            out.append(line)
            i += 1
        else:
            start = i
            while i < n:
                cur = lines[i]
                if not cur.strip() or _opens_fence(_FENCE.match(cur), cur):
                    break
                i += 1
            block = "".join(lines[start:i])
            out.append(block if "\\" not in block else _unescape_prose(block))
    return "".join(out)


def _opens_fence(match: re.Match[str] | None, line: str) -> bool:
    if match is None:
        return False
    marker = match.group(1)
    # CommonMark: a backtick fence's info string cannot contain backticks (otherwise it's inline code).
    return not (marker.startswith("`") and "`" in line[match.end() :])


def _closes(candidate: str, opening: str) -> bool:
    return candidate[0] == opening[0] and len(candidate) >= len(opening)


def _unescape_prose(block: str) -> str:
    out: list[str] = []
    i, n = 0, len(block)
    while i < n:
        hit = _SPECIAL.search(block, i)
        if hit is None:
            out.append(block[i:])
            break
        pos = hit.start()
        if pos > i:
            out.append(block[i:pos])
        if block[pos] == "\\":
            if pos + 1 < n and block[pos + 1] in _PUNCTUATION:
                out.append(block[pos + 1])
                i = pos + 2
            else:
                out.append("\\")
                i = pos + 1
        else:
            run = _BACKTICKS.match(block, pos).end() - pos
            end = _code_span_end(block, pos + run, run)
            out.append(block[pos:end])
            i = end
    return "".join(out)


def _code_span_end(block: str, start: int, run: int) -> int:
    """Index just past the backtick run of exactly ``run`` that closes a code span opened before ``start``; when
    there is none, just past the opening run, which is then literal text."""
    for match in _BACKTICKS.finditer(block, start):
        if len(match.group()) == run:
            return match.end()
    return start
