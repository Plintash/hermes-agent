"""Markdown-aware message chunking for messaging gateways.

The gateway must split long assistant replies for platforms with hard message
limits (Telegram is ~4096 UTF-16 code units) without corrupting Markdown.  The
critical case is fenced code blocks: every emitted chunk should be independently
valid Markdown, and small fenced blocks should move as a whole to the next
message instead of being split just to fill the current bubble.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Literal


LenFn = Callable[[str], int]

_FENCE_RE = re.compile(r"^(?P<indent> {0,3})(?P<fence>`{3,}|~{3,})(?P<info>[^\n]*)\n?$")


@dataclass(frozen=True)
class MarkdownBlock:
    kind: Literal["text", "code"]
    text: str
    fence_char: str = "`"
    fence_len: int = 3
    opener: str = ""
    closer: str = ""


def contains_fenced_code(text: str) -> bool:
    """Return True if *text* contains a Markdown fenced-code opener."""
    return any(_FENCE_RE.match(line) for line in text.splitlines(keepends=True))


def _custom_unit_to_cp(s: str, budget: int, len_fn: LenFn) -> int:
    if len_fn(s) <= budget:
        return len(s)
    lo, hi = 0, len(s)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len_fn(s[:mid]) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _fits(text: str, limit: int, len_fn: LenFn) -> bool:
    return len_fn(text) <= limit


def _strip_trailing_blank(chunks: list[str]) -> list[str]:
    return [chunk.rstrip() for chunk in chunks if chunk and chunk.strip()]


def parse_markdown_blocks(text: str) -> list[MarkdownBlock]:
    """Parse text into coarse Markdown blocks, treating fenced code atomically."""
    lines = text.splitlines(keepends=True)
    blocks: list[MarkdownBlock] = []
    text_buf: list[str] = []
    i = 0

    def flush_text() -> None:
        nonlocal text_buf
        if text_buf:
            blocks.append(MarkdownBlock("text", "".join(text_buf)))
            text_buf = []

    while i < len(lines):
        line = lines[i]
        opener_match = _FENCE_RE.match(line)
        if not opener_match:
            text_buf.append(line)
            i += 1
            continue

        flush_text()
        fence = opener_match.group("fence")
        fence_char = fence[0]
        fence_len = len(fence)
        code_lines = [line]
        i += 1
        while i < len(lines):
            code_lines.append(lines[i])
            close_match = _FENCE_RE.match(lines[i])
            if close_match:
                close_fence = close_match.group("fence")
                if close_fence[0] == fence_char and len(close_fence) >= fence_len:
                    i += 1
                    break
            i += 1
        closer = fence_char * fence_len
        blocks.append(
            MarkdownBlock(
                "code",
                "".join(code_lines),
                fence_char=fence_char,
                fence_len=fence_len,
                opener=line,
                closer=closer,
            )
        )

    flush_text()
    return blocks


def _split_text_block(text: str, limit: int, len_fn: LenFn) -> list[str]:
    if not text:
        return []
    if _fits(text, limit, len_fn):
        return [text]

    chunks: list[str] = []
    remaining = text
    while remaining:
        if _fits(remaining, limit, len_fn):
            chunks.append(remaining)
            break
        cp_limit = _custom_unit_to_cp(remaining, limit, len_fn)
        region = remaining[:cp_limit]
        split_at = region.rfind("\n")
        if split_at < cp_limit // 2:
            split_at = region.rfind(" ")
        if split_at < 1:
            split_at = cp_limit
        chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()
    return chunks


def _split_code_body(body: str, budget: int, len_fn: LenFn) -> list[str]:
    chunks: list[str] = []
    remaining = body
    while remaining:
        if _fits(remaining, budget, len_fn):
            chunks.append(remaining)
            break
        cp_limit = _custom_unit_to_cp(remaining, budget, len_fn)
        region = remaining[:cp_limit]
        split_at = region.rfind("\n")
        if split_at < max(1, cp_limit // 4):
            split_at = cp_limit
        chunks.append(remaining[:split_at])
        remaining = remaining[split_at:].lstrip("\n")
    return chunks


def split_large_code_block(block: MarkdownBlock, limit: int, len_fn: LenFn) -> list[str]:
    """Split one oversized fenced code block into valid fenced chunks."""
    lines = block.text.splitlines(keepends=True)
    opener = block.opener or lines[0]
    closer_line = block.fence_char * block.fence_len
    body_lines = lines[1:]
    if body_lines:
        last = body_lines[-1].strip()
        if re.fullmatch(rf"{re.escape(block.fence_char)}{{{block.fence_len},}}", last):
            body_lines = body_lines[:-1]
    body = "".join(body_lines)

    # Reserve for opener + synthetic closing fence.  If a pathological tiny
    # limit cannot even hold fences comfortably, fall back to a hard split; the
    # gateway's normal safe limit is much larger than this.
    close = "\n" + closer_line
    overhead = len_fn(opener) + len_fn(close)
    budget = max(1, limit - overhead)
    pieces = _split_code_body(body, budget, len_fn)
    chunks: list[str] = []
    for piece in pieces:
        piece = piece.rstrip("\n")
        chunks.append(f"{opener}{piece}{close}")
    return chunks


def _add_markers(chunks: list[str], limit: int, len_fn: LenFn) -> list[str]:
    if len(chunks) <= 1:
        return chunks
    total = len(chunks)
    marked: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        marker = f"[{i}/{total}]\n\n"
        candidate = marker + chunk.lstrip("\n")
        if len_fn(candidate) <= limit:
            marked.append(candidate)
        else:
            # Extremely tight custom limits: keep chunk valid and omit marker
            # rather than risk exceeding the platform hard cap.
            marked.append(chunk)
    return marked


def split_markdown_for_platform(
    text: str,
    limit: int,
    len_fn: LenFn = len,
    *,
    marker_reserve: int = 16,
) -> list[str]:
    """Split Markdown into independently valid platform-sized chunks.

    Fenced code blocks are parsed as blocks.  A small code block that would
    cross the current chunk boundary is moved whole to the next chunk.  Only a
    code block larger than one chunk is split internally, with a synthetic close
    and reopen in every emitted chunk.  Chunk markers are prefixes on their own
    lines, never suffixes on fence lines.
    """
    if len_fn(text) <= limit:
        return [text]

    content_limit = max(1, limit - marker_reserve)
    chunks: list[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current.strip():
            chunks.append(current.rstrip())
        current = ""

    for block in parse_markdown_blocks(text):
        if block.kind == "code":
            if _fits(block.text, content_limit, len_fn):
                if current and not _fits(current + block.text, content_limit, len_fn):
                    flush()
                current += block.text
                continue

            # Oversized code block: split internally.  Flush prose before it so
            # the code chunks remain clean fenced blocks.
            flush()
            chunks.extend(split_large_code_block(block, content_limit, len_fn))
            continue

        for piece in _split_text_block(block.text, content_limit, len_fn):
            if current and not _fits(current + piece, content_limit, len_fn):
                flush()
            if _fits(piece, content_limit, len_fn):
                current += piece
            else:
                flush()
                chunks.extend(_split_text_block(piece, content_limit, len_fn))

    flush()
    chunks = _strip_trailing_blank(chunks)
    if not chunks:
        return [""]
    return _add_markers(chunks, limit, len_fn)
