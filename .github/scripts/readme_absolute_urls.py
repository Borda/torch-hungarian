"""Rewrite repository-relative paths in the README to absolute GitHub URLs before packaging.

Purpose:
    PyPI renders the README outside the repository. Pin its relative paths to the
    GitHub commit being packaged so those links keep working.
Scope:
    Parse CommonMark with markdown-it-py==4.3.0 and GFM tables. Rewrite inline
    link and image destinations, reference definitions and HTML src/href values.
    Image file suffixes use raw.githubusercontent.com. Other paths use github.com blob URLs.
Usage:
    python .github/scripts/readme_absolute_urls.py README.md --repo OWNER/REPO --ref SHA
Outputs:
    Update the input in place and print each rewritten path.
Failure:
    Exit 1 and leave the input intact if a target is missing, leaves the checkout,
    or cannot be mapped back to a unique source span.
Used by:
    The package release workflow installs the pinned parser before running this script.
Limits:
    Source mapping refuses destinations that span lines or lack a unique match
    on the corresponding source line. HTML context is tracked per Markdown block.
"""

import argparse
import posixpath
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote, unquote

from markdown_it import MarkdownIt, helpers, rules_inline
from markdown_it.common.utils import unescapeAll
from markdown_it.helpers.parse_link_destination import _Result
from markdown_it.rules_inline import StateInline
from markdown_it.token import Token

IMAGE_SUFFIXES = (".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp")
_NEWLINE = re.compile(r"\r\n?|\n")
_HTML_TAG_NAME = re.compile(r"<[^\t\n\r\f />]+")
_HTML_ATTRIBUTE = re.compile(
    r"""(?P<name>[^\t\n\r\f /=>]+)(?:[\t\n\r\f ]*=[\t\n\r\f ]*(?P<value>"[^"]*"|'[^']*'|[^>\t\n\r\f ]*))?"""
)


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


@dataclass(frozen=True)
class _Span:
    """Hold a parsed destination and its offsets in the parser's source buffer."""

    start: int
    end: int
    target: str
    html_quote: str | None = None


class _SourceMappingError(ValueError):
    """Report a parsed destination that cannot be safely edited in the original text."""


class _MarkdownURL(str):
    """Carry source provenance through the parser without changing the URL it sees."""

    # `typing.Self` needs Python 3.11 and the package supports 3.10; the script runs on a bare interpreter in CI.
    def __new__(cls, url: str, source: str, span: _Span) -> "_MarkdownURL":  # noqa: PYI034
        """Attach the span from the destination helper to a parser URL."""
        obj = super().__new__(cls, url)
        obj.source = source
        obj.span = span
        return obj


def _link_destination(source: str, start: int, maximum: int) -> _Result:
    """Record the source that the pinned Markdown parser itself decodes."""
    result = helpers.parseLinkDestination(source, start, maximum)
    if result.ok:
        angled = source.startswith("<", start)
        span = _Span(start + angled, result.pos - angled, result.str)
        result.str = _MarkdownURL(result.str, source, span)
    return result


def _html_inline(state: StateInline, silent: bool) -> bool:
    """Record where the parser matched each genuine inline HTML fragment."""
    start = state.pos
    matched = rules_inline.html_inline(state, silent)
    if matched and not silent:
        state.tokens[-1].meta["source_start"] = start
    return matched


class _SourceMarkdown(MarkdownIt):
    """Keep destination offsets on accepted parser tokens."""

    def __init__(self) -> None:
        """Enable tables and emit tokens for definitions, including unused definitions."""
        super().__init__("commonmark", {"inline_definitions": True})
        self.enable("table")
        self.helpers = SimpleNamespace(
            parseLinkDestination=_link_destination,
            parseLinkLabel=helpers.parseLinkLabel,
            parseLinkTitle=helpers.parseLinkTitle,
        )
        self.inline.ruler.at("html_inline", _html_inline)

    def normalizeLink(self, url: str) -> str:
        """Preserve provenance while the parser normalizes and validates a destination."""
        normalized = super().normalizeLink(url)
        if isinstance(url, _MarkdownURL):
            return _MarkdownURL(normalized, url.source, url.span)
        return normalized


class _HTMLTargets(HTMLParser):
    """Locate parsed src and href values within genuine HTML start tags."""

    # Contents of these elements are text even when they contain apparent start tags.
    CDATA_CONTENT_ELEMENTS = ("script", "style", "xmp", "iframe", "noembed", "noframes", "textarea", "title")

    def __init__(self, content: str) -> None:
        """Parse complete start tags and retain their offsets in the supplied content."""
        super().__init__(convert_charrefs=False)
        self.spans: list[_Span] = []
        self.line_starts = [0, *(match.end() for match in re.finditer("\n", content))]
        self.feed(content)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Match attribute spans against the parsed attribute names and order."""
        if not any(name in ("src", "href") and value for name, value in attrs):
            return
        markup = self.get_starttag_text()
        tag_name = _HTML_TAG_NAME.match(markup)
        assert tag_name is not None
        matches = list(_HTML_ATTRIBUTE.finditer(markup, tag_name.end()))
        if [match["name"].lower() for match in matches] != [name for name, _ in attrs]:
            raise _SourceMappingError(f"cannot locate HTML attribute values in {markup!r}")

        line, column = self.getpos()
        offset = self.line_starts[line - 1] + column
        for match, (name, value) in zip(matches, attrs):
            if name not in ("src", "href") or not value:
                continue
            start, end = match.span("value")
            if start == -1:
                raise _SourceMappingError(f"cannot locate HTML {name} value in {markup!r}")
            delimiter = markup[start] if markup[start] in "\"'" else ""
            target = value.strip(" \t\r\n\f")
            self.spans.append(
                _Span(offset + start + bool(delimiter), offset + end - bool(delimiter), target, delimiter)
            )


def _inline_html(token: Token) -> Iterator[_Span]:
    """Parse only the raw HTML fragments of one inline block, with their original offsets."""
    fragments = [child for child in token.children or () if child.type == "html_inline"]
    if not fragments:
        return

    # Keep raw-text context between tags, masking Markdown text and code without moving source positions.
    parts: list[str] = []
    position = 0
    for fragment in fragments:
        start = fragment.meta["source_start"]
        parts.extend([re.sub(r"[^\n]", " ", token.content[position:start]), fragment.content])
        position = start + len(fragment.content)
    yield from _HTMLTargets("".join(parts)).spans


def _document_span(
    source: str, span: _Span, line_map: list[int], lines: list[str], line_starts: list[int], *, in_table: bool
) -> tuple[int, int]:
    """Reconcile a parser offset with the same line in the original Markdown."""
    line = line_map[0] + source.count("\n", 0, span.start)
    error = f"cannot locate destination {span.target!r} unambiguously on README line {line + 1}"
    if line >= line_map[1] or "\n" in source[span.start : span.end]:
        raise _SourceMappingError(error)
    line_start = source.rfind("\n", 0, span.start) + 1
    line_end = source.find("\n", span.end)
    context = source[line_start:] if line_end == -1 else source[line_start:line_end]
    # The block parser can synthesize spaces when a tab straddles the container indent.
    trimmed = context.lstrip(" \t")
    line_start += len(context) - len(trimmed)
    original = lines[line].replace("\0", "\ufffd")

    if in_table and r"\|" in original:
        # The table rule removes one backslash before each escaped pipe in a cell.
        groups = list(re.finditer(r"\\\||.", original))
        original = "".join(group[0][-1] for group in groups)
        columns: list[int] | range = [group.start() for group in groups] + [len(lines[line])]
    else:
        columns = range(len(original) + 1)

    start = original.find(trimmed)
    if start == -1 or original.find(trimmed, start + 1) != -1:
        raise _SourceMappingError(error)
    first, last = start + span.start - line_start, start + span.end - line_start
    if not 0 <= first < last < len(columns):
        raise _SourceMappingError(error)
    return line_starts[line] + columns[first], line_starts[line] + columns[last]


def _parsed_spans(token: Token) -> Iterator[tuple[str, _Span]]:
    """Yield destinations owned by this token, excluding reference uses and image alt text."""
    if token.type == "definition":
        url = token.meta["url"]
        if isinstance(url, _MarkdownURL) and not url.source.lstrip().startswith("[^"):
            yield url.source, url.span
    elif token.type == "html_block":
        for span in _HTMLTargets(token.content).spans:
            yield token.content, span
    elif token.type == "inline":
        for child in token.children or ():
            attr = {"link_open": "href", "image": "src"}.get(child.type)
            url = child.attrGet(attr) if attr else None
            # A reference use inherits the definition's URL. Its original span belongs to a different buffer.
            if isinstance(url, _MarkdownURL) and url.source is token.content:
                yield url.source, url.span
        for span in _inline_html(token):
            yield token.content, span


def _relative_spans(text: str) -> Iterator[tuple[int, int, _Span]]:
    """Find relative destinations and map them to the original document's characters."""
    lines = _NEWLINE.split(text)
    line_starts = [0, *(match.end() for match in _NEWLINE.finditer(text))]
    in_table = False
    for token in _SourceMarkdown().parse(text):
        if token.type in ("table_open", "table_close"):
            in_table = token.type == "table_open"
        if token.map is None:
            continue
        for source, span in _parsed_spans(token):
            if span.target and is_relative(span.target):
                start, end = _document_span(source, span, token.map, lines, line_starts, in_table=in_table)
                yield start, end, span


def _render_url(url: str, html_quote: str | None) -> str:
    """Escape URL suffixes for the syntax surrounding the original destination."""
    # The file path is already quoted. Suffixes may contain decoded Markdown punctuation or HTML entities.
    url = quote(url, safe="%:/?#[]@!$&'*+,;=~-._")
    if html_quote is not None:
        url = escape(url, quote=True)
        return url.replace("=", "&#61;") if not html_quote else url
    return url if unescapeAll(url) == url else url.replace("&", "&amp;")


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
        FileNotFoundError: A relative target does not exist under ``root``.
        _SourceMappingError: A destination cannot be mapped back to one source span.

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
    targets = sorted(_relative_spans(text), key=lambda item: item[0])
    pieces: list[str] = []
    replaced: list[tuple[str, str]] = []
    position = 0
    for start, end, span in targets:
        if start < position:
            raise _SourceMappingError(f"overlapping source spans for destination {span.target!r}")
        url = _absolute_target(span.target, repo, ref, root)
        pieces.extend([text[position:start], _render_url(url, span.html_quote)])
        replaced.append((text[start:end], url))
        position = end
    pieces.append(text[position:])
    return "".join(pieces), replaced


def main() -> int:
    """Rewrite the README named on the command line in place and list each replacement.

    Returns:
        Process exit code: 0 on success, 1 when a target is missing or its source span is ambiguous.

    Examples:
        >>> callable(main)
        True
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("readme", type=Path)
    parser.add_argument("--repo", required=True, help="GitHub repository as owner/name")
    parser.add_argument("--ref", required=True, help="commit SHA, tag or branch to pin URLs to")
    args = parser.parse_args()
    text = args.readme.read_bytes().decode("utf-8")
    try:
        rewritten, replaced = absolutize(text, args.repo, args.ref, args.readme.resolve().parent)
    except (FileNotFoundError, _SourceMappingError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    args.readme.write_bytes(rewritten.encode("utf-8"))
    for relative, url in replaced:
        print(f"{relative} -> {url}")
    print(f"rewrote {len(replaced)} relative path(s) in {args.readme}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
