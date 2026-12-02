"""Rewrite repository-relative paths in the README to absolute GitHub URLs before packaging.

Purpose:
    The README is the package's long description, and PyPI renders it with no repository
    around it, so a relative ``docs/assets/chart.svg`` or ``examples/demo.ipynb`` there
    points nowhere. GitHub renders the same relative paths correctly, so the README keeps
    them and the package build swaps each for an absolute URL.
Scope:
    An image becomes a ``raw.githubusercontent.com`` URL pinned to the commit being built,
    and any other file a ``github.com/<repo>/blob/<ref>/`` link. Inline links, HTML ``src`` and
    ``href`` attributes and reference-style link definitions (``[label]: path``) are rewritten.
    Absolute URLs, protocol-relative URLs, ``mailto:`` links, in-page anchors and footnotes are
    left alone, and so is everything Markdown renders as code: fenced code blocks, indented code
    blocks and inline code spans. Every rewritten path must exist in the checkout; a missing one
    aborts the build instead of publishing a broken link.
"""

import argparse
import bisect
import functools
import re
import sys
from enum import Enum
from pathlib import Path

IMAGE_SUFFIXES = (".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp")
_HTML_ATTRIBUTE = re.compile(r'(?P<head>\b(?:src|href)=")(?P<target>[^"]+)(?P<tail>")')
_MARKDOWN_TARGET = re.compile(r"(?P<head>\]\()(?P<target>[^)\s]+)(?P<tail>[)\s])")
# `[label]: path`, `[label]: <path>` and either with a title. A `[^note]:` footnote is not a link, and a
# line with anything but a title after the path is ordinary text rather than a definition.
_REFERENCE_DEFINITION = re.compile(
    r"^(?P<head> {0,3}\[(?!\^)(?:[^\]\\\n]|\\.)+\]:[ \t]*<?)(?P<target>[^\s<>]+)"
    r"(?P<tail>>?(?:[ \t]+(?:\"[^\"\n]*\"|'[^'\n]*'|\([^()\n]*\)))?[ \t]*\r?)$",
    re.MULTILINE,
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
    path = target.removeprefix("./")
    if path.split("#", 1)[0].split("?", 1)[0].lower().endswith(IMAGE_SUFFIXES):
        return f"https://raw.githubusercontent.com/{repo}/{ref}/{path}"
    return f"https://github.com/{repo}/blob/{ref}/{path}"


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
    """Tell, line by line, whether a Markdown line belongs to a fenced or an indented code block.

    It follows CommonMark as far as a README needs. A fence closes only on a line of the same
    character at least as long as the opening one, and an unclosed fence runs to the end of the
    text. An indented line is code only after a blank line, a heading or more code, and never in
    a list, where indentation continues the list item. Inside a list a fence may be indented
    further, as it is under a list item.
    """

    def __init__(self) -> None:
        self._fence: tuple[str, int] | None = None
        self._in_list = False
        #: The column where the innermost open list item's content starts, 0 outside a list.
        self._content_column = 0
        self._previous = _LineKind.BLANK

    def is_code(self, line: str) -> bool:
        """Consume the next line and tell whether Markdown renders it as code."""
        content = line.rstrip("\r\n")
        indent = _indent_width(content)
        if self._fence is not None:
            self._close_fence(content, indent)
            return True
        blank = not content.strip()
        if not blank and self._previous is _LineKind.BLANK and indent < _LIST_CONTENT_INDENT:
            self._in_list = bool(_LIST_ITEM.match(content))
            self._content_column = 0
        opener = _FENCE_OPEN.match(content)
        if opener and (indent < _CODE_INDENT or self._in_list):
            self._fence = (opener["fence"][0], len(opener["fence"]))
            return True
        self._previous = self._classify(content, indent, blank)
        return self._previous is _LineKind.CODE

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

    def _classify(self, content: str, indent: int, blank: bool) -> _LineKind:
        """Classify a line outside any fence, and note when it opens a list."""
        if blank:
            return _LineKind.BLANK
        if self._starts_code(indent):
            return _LineKind.CODE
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


class _CodeRanges:
    """The parts of a Markdown text that render as code, as sorted, non-overlapping character ranges."""

    def __init__(self, text: str) -> None:
        scanner = _CodeBlockScanner()
        blocks: list[tuple[int, int]] = []
        spans: list[tuple[int, int]] = []
        prose_start = 0
        for line in _LINE.finditer(text):
            if scanner.is_code(line[0]):
                spans.extend(_code_spans(text, prose_start, line.start()))
                blocks.append(line.span())
                prose_start = line.end()
        spans.extend(_code_spans(text, prose_start, len(text)))
        self._blocks = blocks
        self._all = sorted([*blocks, *spans])

    def overlaps(self, start: int, end: int, *, spans: bool = True) -> bool:
        """Tell whether any code lies within ``text[start:end]``.

        Args:
            start: First character of the stretch.
            end: End of the stretch, exclusive.
            spans: Count inline code spans as code; False looks only at fenced and indented blocks.
        """
        ranges = self._all if spans else self._blocks
        index = bisect.bisect_right(ranges, (start, float("inf")))
        if index and ranges[index - 1][1] > start:
            return True
        return index < len(ranges) and ranges[index][0] < end


def _rewrite_target(
    match: re.Match[str],
    code: _CodeRanges,
    repo: str,
    ref: str,
    root: Path,
    replaced: list[tuple[str, str]],
    definition: bool = False,
) -> str:
    """Return the matched link with its target made absolute, or unchanged when it is code or not relative.

    A reference definition is a block of its own, so inline code spans never apply to it: the backticks
    of its title are literal text. Only a fenced or indented code block makes it code.
    """
    target = match["target"]
    if code.overlaps(match.start(), match.end(), spans=not definition) or not is_relative(target):
        return match[0]
    path = target.removeprefix("./").split("#", 1)[0].split("?", 1)[0]
    if not (root / path).exists():
        raise FileNotFoundError(f"README links to {target!r}, which does not exist under {root}")
    url = absolute_url(target, repo, ref)
    replaced.append((target, url))
    return f"{match['head']}{url}{match['tail']}"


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
    """
    replaced: list[tuple[str, str]] = []
    for pattern in (_HTML_ATTRIBUTE, _MARKDOWN_TARGET, _REFERENCE_DEFINITION):
        # Rewriting a target adds no backtick or line, but the offsets shift, so each pass rescans.
        rewrite = functools.partial(
            _rewrite_target,
            code=_CodeRanges(text),
            repo=repo,
            ref=ref,
            root=root,
            replaced=replaced,
            definition=pattern is _REFERENCE_DEFINITION,
        )
        text = pattern.sub(rewrite, text)
    return text, replaced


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
