"""Rewrite repository-relative paths in the README to absolute GitHub URLs before packaging.

Purpose:
    The README is the package's long description, and PyPI renders it with no repository
    around it, so a relative ``docs/assets/chart.svg`` or ``examples/demo.ipynb`` there
    points nowhere. GitHub renders the same relative paths correctly, so the README keeps
    them and the package build swaps each for an absolute URL.
Scope:
    An image becomes a ``raw.githubusercontent.com`` URL pinned to the commit being built,
    and any other file a ``github.com/<repo>/blob/<ref>/`` link. Inline links and images, HTML
    ``src`` and ``href`` attributes and reference-style link definitions (``[label]: path``) are
    rewritten, at the top level, in list items and in blockquotes. A destination may be written
    as ``<path>``, and may follow on the next line of the same paragraph. A definition counts only
    where it opens a paragraph or follows another definition, as in Markdown; a line inside a
    paragraph that merely looks like one is text. Absolute URLs, protocol-relative URLs,
    ``mailto:`` links, in-page anchors and footnotes are left alone. So are fenced code blocks,
    indented code blocks, inline code spans, inside blockquotes too, and HTML comments, where the
    script's model of Markdown recognises them; see Limits. Every rewritten path, with its percent
    escapes decoded and its ``.`` and ``..`` segments resolved, must exist in the checkout; a
    missing one, or one that leaves the checkout, aborts the build instead of publishing a broken
    link.
Limits:
    The script models only part of Markdown, and outside that part it can err both ways. The forms
    below are known examples, not a complete list.

    A relative link in these forms stays relative with no message: a reference definition on a list
    item's marker line, or indented four or more columns under an item; a ``src`` or ``href`` value
    in single quotes or without quotes; a reference definition in a blockquote opened on a list
    item's marker line or indented four or more columns; a reference definition whose label or title
    spans lines; a destination holding a backslash escape or parentheses nested more than one level
    deep; a ``SRC`` or ``HREF`` attribute in capitals, or with spaces around ``=``; a link between
    backticks that sit in different cells of a table.

    Text in these places renders as text or code but is still read as a link, so a missing target
    there aborts the build: ``src="..."`` or ``href="..."`` written in prose; a raw HTML block other
    than a comment, such as ``<pre>``; the rest of a line that opens with an HTML comment; the text
    after an unclosed ``<!--``; a fence in a blockquote opened on a list item's marker line; a
    destination on the line after ``](`` followed by a title that never closes; some indented code
    inside list items; ``](path)`` in prose with no link open before it, or after
    escaped brackets.
"""

import argparse
import bisect
import posixpath
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from urllib.parse import quote, unquote

IMAGE_SUFFIXES = (".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp")
_HTML_ATTRIBUTE = re.compile(r'\b(?:src|href)="(?P<target>[^"]+)"')
# A link destination: `<path>` with no line break, bracket or backslash inside, or a bare run with no space,
# control character, angle bracket or backslash, holding parentheses only as balanced pairs one level deep.
_DESTINATION = r"(?:<(?P<angle>[^<>\n\\]+)>|(?P<bare>(?:[^\s()<>\\]|\([^\s()<>\\]*\))+))"
# A title may follow a destination in the same paragraph.
_TITLE_CONTENT = (
    r"""(?:"(?:\\[^\r\n]|[^"\\{breaks}])*"|'(?:\\[^\r\n]|[^'\\{breaks}])*'|\((?:\\[^\r\n]|[^()\\{breaks}])*\))"""
)
_TITLE = _TITLE_CONTENT.format(breaks=r"\r\n")
_INLINE_TITLE = _TITLE_CONTENT.format(breaks="")
_LINK_SPACE = r"[ \t]*(?:\r?\n(?: {0,3}>[ \t]?)*[ \t]*)?"
_INLINE_LINK = re.compile(
    r"\]\("
    + _LINK_SPACE
    + _DESTINATION
    + rf"(?:(?=[ \t\r\n]){_LINK_SPACE}(?P<title>{_INLINE_TITLE}))?"
    + _LINK_SPACE
    + r"\)"
)
# A reference definition starts its paragraph or follows another definition. Its destination may follow
# on the next line, and only a valid title may follow the destination. A footnote is not a link.
_DEFINITION = re.compile(
    r" {0,3}\[(?!\^)(?:[^\]\\\n]|\\.)+\]:[ \t]*\n?[ \t]*"
    + _DESTINATION
    + rf"(?:[ \t]+(?P<title>{_TITLE}))?[ \t]*(?=\n|\Z)"
)
# A definition's title may stand alone on the line after its destination.
_TITLE_LINE = re.compile(rf"[ \t]*{_TITLE}[ \t]*")
# An HTML comment block starts on a line that opens with `<!--` and ends on the line holding `-->`.
_COMMENT_OPEN = re.compile(r" {0,3}<!--")
# A blockquote marker: up to three spaces, `>` and one optional space or tab.
_QUOTE_MARKER = re.compile(r" {0,3}>[ \t]?")
# A rule of three or more `-`, `*` or `_`, and the `=` or `-` underline that makes a paragraph a heading.
_THEMATIC_BREAK = re.compile(r" {0,3}(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})$")
_SETEXT_UNDERLINE = re.compile(r" {0,3}(?:=+|-+)[ \t]*$")
# A line that opens a new block instead of continuing a paragraph lazily: a fence, a heading, a list item,
# a rule or an HTML comment.
_PARAGRAPH_BREAK = re.compile(
    r" {0,3}(?:`{3,}|~{3,}|#{1,6}(?:[ \t]|$)|(?:[-+*]|\d{1,9}[.)])(?:[ \t]|$)|(?:[-*_][ \t]*){3,}$|<!--)"
)
# A fence is three or more backticks or tildes; a backtick fence's info string has no backtick.
_FENCE_OPEN = re.compile(r"[ \t]*(?P<fence>`{3,}(?=[^`]*$)|~{3,})")
_FENCE_CLOSE = re.compile(r"[ \t]*(?P<fence>`{3,}|~{3,})[ \t]*$")
_LIST_ITEM = re.compile(r" {0,3}(?:[-+*]|\d{1,9}[.)])(?:[ \t]|$)")
# The marker of a list item and the spaces after it: they set the column where the item's content starts.
_LIST_MARKER = re.compile(r"(?P<indent>[ \t]*)(?P<marker>[-+*]|\d{1,9}[.)])(?P<gap> *)")
_ATX_HEADING = re.compile(r" {0,3}#{1,6}(?:[ \t]|$)")
_LINE = re.compile(r"[^\n]*\n|[^\n]+")
_BACKTICKS = re.compile(r"`+")
# A code span stays inside one paragraph. It cannot reach past a blank line or into a line that starts
# another block: a list item, a heading, a blockquote or a table row.
_SPAN_BARRIER = re.compile(
    r"\n(?=[ \t]*(?:\n|$)| {0,3}(?:[-+*]|\d{1,9}[.)])(?:[ \t]|$)| {0,3}#{1,6}(?:[ \t]|$)| {0,3}>|[ \t]*\|)",
    re.MULTILINE,
)
# Markdown starts an indented code block at four columns, with a tab advancing to the next stop of four.
_CODE_INDENT = 4
# A line indented less than this after a blank line, and not itself a list item, ends a list.
_LIST_CONTENT_INDENT = 2


class _LineKind(Enum):
    """What a non-fenced Markdown line was, which decides whether an indented line after it is code."""

    BLANK = "blank"
    #: Text that an indented line continues, so the indented line is not code.
    PARAGRAPH = "paragraph"
    #: A heading or a closing fence, which an indented code block may follow directly.
    BREAK = "break"
    CODE = "code"


def is_relative(target: str) -> bool:
    """Tell whether a link target is a repository-relative path.

    Args:
        target: The ``src``/``href`` value or Markdown link target.

    Returns:
        True for a path inside the repository, False for URLs, anchors and ``mailto:``.

    Examples:
        >>> is_relative("docs/assets/chart.svg")
        True
        >>> is_relative("https://example.com/a.png")
        False
        >>> is_relative("#license")
        False
    """
    return not (re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target) or target.startswith(("#", "//", "/")))


def _split_target(target: str) -> tuple[str, str]:
    """Split a relative target into the file path it names, decoded and normalised, and its query or fragment.

    The query and fragment are cut off before decoding, so an escaped ``#`` or ``?`` stays part of the file name.
    """
    cut = re.search(r"[?#]", target)
    head, tail = (target[: cut.start()], target[cut.start() :]) if cut else (target, "")
    return posixpath.normpath(unquote(head)), tail


def absolute_url(target: str, repo: str, ref: str) -> str:
    """Build the absolute URL for a repository-relative target.

    Args:
        target: Relative path, optionally with a ``?query`` or ``#fragment``.
        repo: ``owner/name`` of the GitHub repository.
        ref: Commit SHA, tag or branch the URLs are pinned to.

    Returns:
        A ``raw.githubusercontent.com`` URL for an image, a ``github.com`` blob URL otherwise.

    Examples:
        >>> absolute_url("./docs/assets/chart.svg", "org/repo", "abc123")
        'https://raw.githubusercontent.com/org/repo/abc123/docs/assets/chart.svg'
        >>> absolute_url("LICENSE#L3", "org/repo", "abc123")
        'https://github.com/org/repo/blob/abc123/LICENSE#L3'
    """
    path, tail = _split_target(target)
    # Encoded again from the decoded path, so the URL names exactly the file whose existence was checked.
    link = f"{quote(path, safe='/')}{tail}"
    if path.lower().endswith(IMAGE_SUFFIXES):
        return f"https://raw.githubusercontent.com/{repo}/{ref}/{link}"
    return f"https://github.com/{repo}/blob/{ref}/{link}"


def _indent_width(line: str) -> int:
    """Count the columns of leading whitespace, with a tab advancing to the next multiple of four."""
    width = 0
    for char in line:
        if char == " ":
            width += 1
        elif char == "\t":
            width += _CODE_INDENT - width % _CODE_INDENT
        else:
            break
    return width


class _CodeBlockScanner:
    """Classify, line by line, the Markdown lines of one container: the document or one blockquote.

    It follows CommonMark as far as a README needs. A fence closes only on a line of the same
    character at least as long as the opening one, and an unclosed fence runs to the end of its
    container. An indented line is code only after a blank line, a heading or more code, and never
    in a list, where indentation continues the list item. Inside a list a fence may be indented
    further, as it is under a list item. A heading, a rule, a heading underline and an HTML comment
    block end a paragraph, so the next line starts a new one.
    """

    def __init__(self) -> None:
        self._fence: tuple[str, int] | None = None
        self._in_comment = False
        self._in_list = False
        #: The column where the innermost open list item's content starts, 0 outside a list.
        self._content_column = 0
        self._previous = _LineKind.BLANK

    @property
    def in_fence(self) -> bool:
        """Tell whether a fenced code block is open."""
        return self._fence is not None

    @property
    def paragraph_open(self) -> bool:
        """Tell whether the last line was paragraph text, which the next line may continue."""
        return self._fence is None and self._previous is _LineKind.PARAGRAPH

    def interrupt(self) -> None:
        """End the open paragraph, as a blockquote that starts inside this container does."""
        self._previous = _LineKind.BREAK

    def read(self, content: str) -> _LineKind:
        """Consume the next line, without its line ending, and return its kind; every fence line is code."""
        indent = _indent_width(content)
        if self._fence is not None:
            self._close_fence(content, indent)
            return _LineKind.CODE
        if self._in_comment or (indent < _CODE_INDENT and _COMMENT_OPEN.match(content)):
            return self._read_comment(content)
        blank = not content.strip()
        if not blank and self._previous is _LineKind.BLANK and indent < _LIST_CONTENT_INDENT:
            self._in_list = bool(_LIST_ITEM.match(content))
            self._content_column = 0
        opener = _FENCE_OPEN.match(content)
        if opener and (indent < _CODE_INDENT or self._in_list):
            self._fence = (opener["fence"][0], len(opener["fence"]))
            return _LineKind.CODE
        self._previous = self._classify(content, indent, blank)
        return self._previous

    def _close_fence(self, content: str, indent: int) -> None:
        """End the open fence when the line is a closing fence for it."""
        assert self._fence is not None
        char, length = self._fence
        closer = _FENCE_CLOSE.match(content)
        if not closer or (indent >= _CODE_INDENT and not self._in_list):
            return
        if closer["fence"][0] == char and len(closer["fence"]) >= length:
            self._fence = None
            self._previous = _LineKind.BREAK

    def _read_comment(self, content: str) -> _LineKind:
        """Consume a line of an HTML comment block, which ends on the line holding ``-->``."""
        opening = 0 if self._in_comment else content.index("<!--") + len("<!--")
        self._in_comment = "-->" not in content[opening:]
        self._previous = _LineKind.BREAK
        return _LineKind.BREAK

    def _classify(self, content: str, indent: int, blank: bool) -> _LineKind:
        """Classify a line outside any fence, and note when it opens a list."""
        if blank:
            return _LineKind.BLANK
        if self._starts_code(indent):
            return _LineKind.CODE
        # A rule, or the underline of a heading written as a paragraph over `===` or `---`, ends the paragraph.
        if _THEMATIC_BREAK.match(content) or (
            self._previous is _LineKind.PARAGRAPH and _SETEXT_UNDERLINE.match(content)
        ):
            return _LineKind.BREAK
        if _LIST_ITEM.match(content):
            self._in_list = True
            self._content_column = self._item_content_column(content)
        return _LineKind.BREAK if _ATX_HEADING.match(content) else _LineKind.PARAGRAPH

    def _starts_code(self, indent: int) -> bool:
        """Tell whether a non-blank line at this indentation is indented code.

        Outside a list it needs four columns and may not continue a paragraph. Inside a list item the
        code is indented four columns past the item's content, and follows a blank line or more code.
        """
        if not self._in_list:
            return indent >= _CODE_INDENT and self._previous is not _LineKind.PARAGRAPH
        return (
            indent >= self._content_column + _CODE_INDENT
            and self._content_column > 0
            and self._previous in (_LineKind.BLANK, _LineKind.CODE)
        )

    @staticmethod
    def _item_content_column(content: str) -> int:
        """Return the column where the content of the list item on this line starts."""
        marker = _LIST_MARKER.match(content)
        assert marker is not None
        gap = len(marker["gap"])
        width = _indent_width(marker["indent"]) + len(marker["marker"])
        # Five or more spaces after the marker start indented code inside the item, so the content column is one.
        return width + (gap if 1 <= gap <= _CODE_INDENT else 1)


def _quote_markers(content: str, limit: int | None = None) -> tuple[int, int]:
    """Count the blockquote markers that open a line, at most ``limit``, and return the count and where they end."""
    count = offset = 0
    while limit is None or count < limit:
        marker = _QUOTE_MARKER.match(content, offset)
        if marker is None:
            break
        count += 1
        offset = marker.end()
    return count, offset


def _continues_lazily(content: str) -> bool:
    """Tell whether a line without its quote's markers can still continue the quote's open paragraph."""
    return bool(content.strip()) and not _PARAGRAPH_BREAK.match(content)


@dataclass(frozen=True)
class _Line:
    """One Markdown line as the block reader saw it."""

    #: Offset of the line in the text.
    start: int
    #: Offset where the line's content starts, after its blockquote markers.
    content_start: int
    #: The content, without blockquote markers or line ending.
    text: str
    kind: _LineKind
    #: True for the first line of a paragraph, where a reference definition may start.
    starts_paragraph: bool

    @property
    def continues_paragraph(self) -> bool:
        """Tell whether the line is paragraph text that continues the paragraph above it."""
        return self.kind is _LineKind.PARAGRAPH and not self.starts_paragraph


class _BlockReader:
    """Read Markdown lines through nested blockquotes, with one code-block scanner per quote depth.

    A line continues the open quotes whose markers it repeats. A line that repeats fewer of them
    continues the innermost quote only as a lazy paragraph line; otherwise the quotes it leaves end,
    and so does any fence or code block inside them. New markers open quotes unless the line is
    inside a fence, where they are code.
    """

    def __init__(self) -> None:
        self._levels = [_CodeBlockScanner()]

    def read(self, content: str) -> tuple[_LineKind, int, bool]:
        """Consume a line without its ending.

        Returns:
            The line's kind, the offset where its content starts after the quote markers, and whether
            it starts a paragraph.
        """
        depth, offset = _quote_markers(content, len(self._levels) - 1)
        rest = content[offset:]
        if depth < len(self._levels) - 1:
            if self._levels[-1].paragraph_open and _continues_lazily(rest):
                return self._levels[-1].read(rest), offset, False
            del self._levels[depth + 1 :]
        if not self._levels[-1].in_fence:
            opened, length = _quote_markers(rest)
            if opened:
                self._levels[-1].interrupt()
                self._levels.extend(_CodeBlockScanner() for _ in range(opened))
                offset += length
                rest = rest[length:]
        scanner = self._levels[-1]
        continued = scanner.paragraph_open and not _LIST_ITEM.match(rest)
        kind = scanner.read(rest)
        return kind, offset, kind is _LineKind.PARAGRAPH and not continued


def _escaped(text: str, index: int) -> bool:
    """Tell whether the character at ``index`` follows an odd number of backslashes."""
    count = 0
    while index - count > 0 and text[index - count - 1] == "\\":
        count += 1
    return count % 2 == 1


def _span_limit(text: str, opener: int, end: int) -> int:
    """Find where a code span opened at ``opener`` must close by: the end of its paragraph, or of its heading line."""
    line_start = text.rfind("\n", 0, opener) + 1
    if _ATX_HEADING.match(text, line_start):
        line_end = text.find("\n", opener, end)
        return end if line_end == -1 else line_end
    barrier = _SPAN_BARRIER.search(text, opener, end)
    return barrier.start() if barrier else end


def _code_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Find the inline code spans in ``text[start:end]``, a stretch that holds no code block.

    A run of backticks opens a span that the next run of the same length in the same paragraph
    closes. A run with no such partner is literal text, and so is a backtick escaped by a backslash.
    """
    spans: list[tuple[int, int]] = []
    position = start
    while (opener := _BACKTICKS.search(text, position, end)) is not None:
        run_start = opener.start() + _escaped(text, opener.start())
        length = opener.end() - run_start
        position = opener.end()
        limit = _span_limit(text, opener.start(), end)
        closer = next((run for run in _BACKTICKS.finditer(text, position, limit) if len(run[0]) == length), None)
        if length and closer is not None:
            spans.append((run_start, closer.end()))
            position = closer.end()
    return spans


def _html_comments(text: str, start: int, end: int, literals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Find closed comments whose openers are outside code and titles and are not escaped."""
    comments = []
    position = start
    while (opener := text.find("<!--", position, end)) != -1:
        position = opener + len("<!--")
        if _escaped(text, opener) or _overlaps(literals, opener, opener + 1):
            continue
        closer = text.find("-->", position, end)
        if closer == -1:
            break
        position = closer + len("-->")
        comments.append((opener, position))
    return comments


def _merged(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort ranges and merge the ones that overlap, so each offset lies in at most one."""
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _overlaps(ranges: list[tuple[int, int]], start: int, end: int) -> bool:
    """Tell whether any of the sorted, disjoint ``ranges`` lies within ``[start, end)``."""
    index = bisect.bisect_right(ranges, (start, float("inf")))
    if index and ranges[index - 1][1] > start:
        return True
    return index < len(ranges) and ranges[index][0] < end


class _Layout:
    """A Markdown text as the block reader saw it: its lines, and the ranges that are code or comments."""

    def __init__(self, text: str) -> None:
        reader = _BlockReader()
        self.lines: list[_Line] = []
        blocks: list[tuple[int, int]] = []
        spans: list[tuple[int, int]] = []
        comments: list[tuple[int, int]] = []
        for match in _LINE.finditer(text):
            content = match[0].rstrip("\r\n")
            kind, offset, starts = reader.read(content)
            self.lines.append(_Line(match.start(), match.start() + offset, content[offset:], kind, starts))
            if kind is _LineKind.CODE:
                blocks.append(match.span())

        self._line_starts = [line.start for line in self.lines]
        self.definitions = list(_reference_definitions(self.lines))
        self.inline_links: list[re.Match[str]] = []
        titles = [title for _, title in self.definitions if title is not None]
        prose_start = 0
        for start, end in [*blocks, (len(text), len(text))]:
            links = [
                match
                for match in _INLINE_LINK.finditer(text, prose_start, start)
                if self._one_paragraph(match.start(), match.end() - 1)
            ]
            self.inline_links.extend(links)
            inline_titles = [match.span("title") for match in links if match["title"] is not None]
            found = _code_spans(text, prose_start, start)
            spans.extend(found)
            comments.extend(_html_comments(text, prose_start, start, _merged([*found, *titles, *inline_titles])))
            prose_start = end
        self._hidden = _merged([*blocks, *spans, *comments])
        self._unrendered = _merged([*blocks, *comments])

    def _one_paragraph(self, start: int, end: int) -> bool:
        """Tell whether each line after the start of an inline link continues the same paragraph."""
        first = bisect.bisect_right(self._line_starts, start)
        last = bisect.bisect_right(self._line_starts, end)
        return all(line.continues_paragraph for line in self.lines[first:last])

    def hides(self, start: int, end: int, *, spans: bool = True) -> bool:
        """Tell whether code or an HTML comment lies within ``text[start:end]``.

        Args:
            start: First character of the stretch.
            end: End of the stretch, exclusive.
            spans: Count inline code spans; False looks only at code blocks and comments.
        """
        return _overlaps(self._hidden if spans else self._unrendered, start, end)


def _destination(match: re.Match[str]) -> tuple[int, int]:
    """Return the span of the destination a link or definition match holds, without its angle brackets."""
    return match.span("angle" if match["angle"] is not None else "bare")


def _inline_targets(layout: _Layout) -> Iterator[tuple[int, int]]:
    """Yield the destinations of complete inline links and images outside code and comments."""
    for match in layout.inline_links:
        start, end = _destination(match)
        if not layout.hides(match.start(), end):
            yield start, end


def _attribute_targets(text: str, layout: _Layout) -> Iterator[tuple[int, int]]:
    """Yield the values of HTML ``src`` and ``href`` attributes outside code and comments."""
    for match in _HTML_ATTRIBUTE.finditer(text):
        if not layout.hides(match.start(), match.end()):
            yield match.span("target")


def _read_definition(lines: list[_Line], index: int) -> tuple[tuple[int, int], tuple[int, int] | None, int] | None:
    """Read a reference definition's destination span, optional title span and line count."""
    first = lines[index]
    following = lines[index + 1] if index + 1 < len(lines) and lines[index + 1].continues_paragraph else None
    text = first.text if following is None else f"{first.text}\n{following.text}"
    match = _DEFINITION.match(text)
    if match is None:
        return None
    start, end = _destination(match)
    if start <= len(first.text):
        used, shift = 1, first.content_start
    else:
        assert following is not None
        used, shift = 2, following.content_start - len(first.text) - 1
    title = None
    after = index + used
    if match["title"] is not None:
        title_start, title_end = match.span("title")
        title = title_start + shift, title_end + shift
    elif after < len(lines) and lines[after].continues_paragraph and _TITLE_LINE.fullmatch(lines[after].text):
        line = lines[after]
        title = line.content_start, line.content_start + len(line.text)
        used += 1
    return (start + shift, end + shift), title, used


def _reference_definitions(lines: list[_Line]) -> Iterator[tuple[tuple[int, int], tuple[int, int] | None]]:
    """Yield definition destination and title spans at the start of a Markdown paragraph."""
    index = 0
    may_define = False
    while index < len(lines):
        may_define = lines[index].starts_paragraph or (may_define and lines[index].continues_paragraph)
        found = _read_definition(lines, index) if may_define else None
        if found is None:
            may_define = False
            index += 1
            continue
        target, title, used = found
        index += used
        yield target, title


def _definition_targets(layout: _Layout) -> Iterator[tuple[int, int]]:
    """Yield reference destinations outside code blocks and comments."""
    for target, _ in layout.definitions:
        # A title's backticks are literal text, so only code blocks and comments can hide a definition.
        if not layout.hides(*target, spans=False):
            yield target


def _absolute_target(target: str, repo: str, ref: str, root: Path) -> str:
    """Return the absolute URL for a relative target that exists under ``root``."""
    path, _ = _split_target(target)
    outside = path == ".." or path.startswith(("../", "/"))
    try:
        # Checking existence alone follows symlinks without enforcing the checkout boundary.
        exists_under_root = not outside and (root / path).resolve(strict=True).is_relative_to(root.resolve())
    except (OSError, RuntimeError):
        exists_under_root = False
    if not exists_under_root:
        raise FileNotFoundError(f"README links to {target!r}, which does not exist under {root}")
    return absolute_url(target, repo, ref)


def absolutize(text: str, repo: str, ref: str, root: Path) -> tuple[str, list[tuple[str, str]]]:
    """Replace every repository-relative link target in Markdown/HTML text.

    Args:
        text: README content.
        repo: ``owner/name`` of the GitHub repository.
        ref: Commit SHA, tag or branch the URLs are pinned to.
        root: Repository root every relative target must exist under.

    Returns:
        The rewritten text and the ``(relative, absolute)`` pairs that were replaced.

    Raises:
        FileNotFoundError: A relative target outside code does not exist under ``root``.

    Examples:
        >>> import tempfile
        >>> root = Path(tempfile.mkdtemp())
        >>> _ = (root / "LICENSE").write_text("")
        >>> text, pairs = absolutize("[License](LICENSE) [top](#top)", "org/repo", "abc", root)
        >>> text
        '[License](https://github.com/org/repo/blob/abc/LICENSE) [top](#top)'
        >>> absolutize("```\\n[x](missing)\\n```\\n", "org/repo", "abc", root)[1]
        []
        >>> absolutize("Write `[x](missing)` for a link.", "org/repo", "abc", root)[1]
        []
        >>> absolutize("[license]: LICENSE", "org/repo", "abc", root)[0]
        '[license]: https://github.com/org/repo/blob/abc/LICENSE'
        >>> absolutize("> ```\\n> [x](missing)\\n> ```\\n", "org/repo", "abc", root)[1]
        []
    """
    layout = _Layout(text)
    targets = sorted({*_inline_targets(layout), *_attribute_targets(text, layout), *_definition_targets(layout)})
    pieces: list[str] = []
    replaced: list[tuple[str, str]] = []
    position = 0
    for start, end in targets:
        target = text[start:end]
        if start < position or not is_relative(target):
            continue
        url = _absolute_target(target, repo, ref, root)
        pieces += [text[position:start], url]
        replaced.append((target, url))
        position = end
    pieces.append(text[position:])
    return "".join(pieces), replaced


def main() -> int:
    """Rewrite the README named on the command line in place and list each replacement.

    Returns:
        Process exit code: 0 on success, 1 when a relative target is missing.

    Examples:
        >>> callable(main)
        True
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("readme", type=Path)
    parser.add_argument("--repo", required=True, help="GitHub repository as owner/name")
    parser.add_argument("--ref", required=True, help="commit SHA, tag or branch to pin URLs to")
    args = parser.parse_args()
    text = args.readme.read_text(encoding="utf-8")
    try:
        rewritten, replaced = absolutize(text, args.repo, args.ref, args.readme.resolve().parent)
    except FileNotFoundError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    args.readme.write_text(rewritten, encoding="utf-8")
    for relative, url in replaced:
        print(f"{relative} -> {url}")
    print(f"rewrote {len(replaced)} relative path(s) in {args.readme}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
