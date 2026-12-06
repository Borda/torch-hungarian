"""Tests for the README relative-path rewrite run before packaging."""

import importlib.util
import itertools
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "readme_absolute_urls.py"
RAW = "https://raw.githubusercontent.com/org/repo/abc123"
BLOB = "https://github.com/org/repo/blob/abc123"


def _lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


#: Each container a snippet can sit in: the top level, the body of a list item, and a blockquote.
CONTAINERS: dict[str, Callable[[str], str]] = {
    "top-level": lambda text: text,
    "list-item": lambda text: "- item\n\n" + "".join(f"  {line}" for line in _lines(text)),
    "blockquote": lambda text: "".join(f"> {line}" for line in _lines(text)),
}
#: Snippets that link to a file in the checkout, with the text each becomes.
LINKS = {
    "inline-link": ("[x](LICENSE)\n", f"[x]({BLOB}/LICENSE)\n"),
    "image": ("![x](docs/assets/chart.svg)\n", f"![x]({RAW}/docs/assets/chart.svg)\n"),
    "angle-bracket-destination": ("[x](<LICENSE>)\n", f"[x](<{BLOB}/LICENSE>)\n"),
    "destination-after-spaces": ('[x](  LICENSE "title")\n', f'[x](  {BLOB}/LICENSE "title")\n'),
    "destination-on-next-line": ("[x](\nLICENSE)\n", f"[x](\n{BLOB}/LICENSE)\n"),
    "html-attribute": ('<img src="docs/assets/chart.svg">\n', f'<img src="{RAW}/docs/assets/chart.svg">\n'),
    "reference-definition": ("[x]: LICENSE\n", f"[x]: {BLOB}/LICENSE\n"),
    "definition-destination-on-next-line": ("[x]:\nLICENSE\n", f"[x]:\n{BLOB}/LICENSE\n"),
}
#: Snippets whose link-like text Markdown renders as code, as a comment or as plain text; each target is missing.
NOT_LINKS = {
    "definition-like-paragraph-line": "Some text\n[x]: missing.svg\n",
    "fenced-code": "```\n[x](missing.svg)\n```\n",
    "indented-code": "    [x](missing.svg)\n",
    "code-span": "`[x](missing.svg)`\n",
    "html-comment": '<!-- [x](missing.svg) <img src="missing.svg"> -->\n',
}


@pytest.fixture(scope="module")
def rewriter() -> ModuleType:
    """Load the README rewrite script by path; it is a build step, not an importable package module."""
    spec = importlib.util.spec_from_file_location("readme_absolute_urls", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """Build a repository root holding one chart and a LICENSE."""
    (tmp_path / "docs" / "assets").mkdir(parents=True)
    (tmp_path / "docs" / "assets" / "chart.svg").write_text("<svg/>")
    (tmp_path / "LICENSE").write_text("")
    return tmp_path


def run_cli(readme: Path) -> subprocess.CompletedProcess[str]:
    """Run the rewrite script on a README the way the publish workflow does."""
    command = [sys.executable, str(SCRIPT), str(readme), "--repo", "org/repo", "--ref", "abc123"]
    return subprocess.run(command, text=True, capture_output=True, check=False)


class TestAbsolutize:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ('<img src="docs/assets/chart.svg" />', f'<img src="{RAW}/docs/assets/chart.svg" />'),
            ("![chart](./docs/assets/chart.svg)", f"![chart]({RAW}/docs/assets/chart.svg)"),
            ("[License](LICENSE)", f"[License]({BLOB}/LICENSE)"),
            ('<a href="LICENSE">x</a>', f'<a href="{BLOB}/LICENSE">x</a>'),
            ("[top](#license)", "[top](#license)"),
            ('<img src="https://example.com/a.png" />', '<img src="https://example.com/a.png" />'),
            ("```\n![chart](missing.svg)\n```\n", "```\n![chart](missing.svg)\n```\n"),
        ],
    )
    def test_rewrites(self, rewriter: ModuleType, checkout: Path, text: str, expected: str) -> None:
        """Images pin to the commit, other files link to the blob, and anchors, URLs and code stay."""
        assert rewriter.absolutize(text, "org/repo", "abc123", checkout)[0] == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("[license]: LICENSE\n", f"[license]: {BLOB}/LICENSE\n", id="reference-definition"),
            pytest.param(
                '[chart]: ./docs/assets/chart.svg "Chart"\n',
                f'[chart]: {RAW}/docs/assets/chart.svg "Chart"\n',
                id="reference-definition-with-title",
            ),
            pytest.param(
                "   [license]: <LICENSE>\n", f"   [license]: <{BLOB}/LICENSE>\n", id="reference-angle-brackets"
            ),
            pytest.param("[`LICENSE`](LICENSE)", f"[`LICENSE`]({BLOB}/LICENSE)", id="link-text-is-code"),
            pytest.param(
                "`code` and [License](LICENSE)", f"`code` and [License]({BLOB}/LICENSE)", id="after-code-span"
            ),
            pytest.param("a ` b [License](LICENSE)", f"a ` b [License]({BLOB}/LICENSE)", id="unpaired-backtick"),
            pytest.param("\\` [License](LICENSE) `", f"\\` [License]({BLOB}/LICENSE) `", id="escaped-backtick"),
            pytest.param(
                "` a\n\n[License](LICENSE) `\n", f"` a\n\n[License]({BLOB}/LICENSE) `\n", id="span-across-paragraphs"
            ),
            pytest.param(
                "- a ` b\n- [License](LICENSE) `\n",
                f"- a ` b\n- [License]({BLOB}/LICENSE) `\n",
                id="span-across-list-items",
            ),
            pytest.param(
                "Intro\n\n# A ` b\n[License](LICENSE) `\n",
                f"Intro\n\n# A ` b\n[License]({BLOB}/LICENSE) `\n",
                id="span-across-heading",
            ),
            pytest.param(
                "| a ` |\n| --- |\n| [License](LICENSE) ` |\n",
                f"| a ` |\n| --- |\n| [License]({BLOB}/LICENSE) ` |\n",
                id="span-across-table-rows",
            ),
            pytest.param(
                "~~~\n```\n~~~\n[License](LICENSE)\n",
                f"~~~\n```\n~~~\n[License]({BLOB}/LICENSE)\n",
                id="after-tilde-fence",
            ),
            pytest.param(
                "````\n```\n````\n[License](LICENSE)\n",
                f"````\n```\n````\n[License]({BLOB}/LICENSE)\n",
                id="after-long-fence",
            ),
            pytest.param(
                "text\n    [License](LICENSE)\n", f"text\n    [License]({BLOB}/LICENSE)\n", id="paragraph-continuation"
            ),
            pytest.param(
                "- item\n\n    [License](LICENSE)\n", f"- item\n\n    [License]({BLOB}/LICENSE)\n", id="list-paragraph"
            ),
            pytest.param(
                "1. item\n\n    - [License](LICENSE)\n",
                f"1. item\n\n    - [License]({BLOB}/LICENSE)\n",
                id="nested-list-item",
            ),
            pytest.param(
                '[license]: LICENSE "License for `torch-hungarian`"\n',
                f'[license]: {BLOB}/LICENSE "License for `torch-hungarian`"\n',
                id="definition-title-with-backticks",
            ),
            pytest.param(
                "Text with `code`\n\n[license]: LICENSE 'a `b` c'\n",
                f"Text with `code`\n\n[license]: {BLOB}/LICENSE 'a `b` c'\n",
                id="definition-title-after-a-code-span",
            ),
            pytest.param(
                "- item\n\n    still the item\n\n  [License](LICENSE)\n",
                f"- item\n\n    still the item\n\n  [License]({BLOB}/LICENSE)\n",
                id="list-paragraph-below-the-code-indent",
            ),
        ],
    )
    def test_rewrites_outside_code(self, rewriter: ModuleType, checkout: Path, text: str, expected: str) -> None:
        """Reference definitions and links next to code, after a closed fence or indented in lists are rewritten."""
        assert rewriter.absolutize(text, "org/repo", "abc123", checkout)[0] == expected

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("Write `[x](missing.svg)` for a link.", id="code-span"),
            pytest.param("``a ` [x](missing.svg)``", id="double-backtick-span"),
            pytest.param('`<img src="missing.svg">`', id="html-in-code-span"),
            pytest.param("`a\n[x](missing.svg)`", id="code-span-over-two-lines"),
            pytest.param("Text\n\n    [x](missing.svg)\n", id="indented-code-after-blank"),
            pytest.param("    ![x](missing.svg)\n", id="indented-code-at-start"),
            pytest.param("# Title\n    [x](missing.svg)\n", id="indented-code-after-heading"),
            pytest.param("\t[x](missing.svg)\n", id="tab-indented-code"),
            pytest.param("~~~\n```\n[x](missing.svg)\n~~~\n", id="backticks-inside-tilde-fence"),
            pytest.param("````\n```\n[x](missing.svg)\n````\n", id="short-fence-inside-long-fence"),
            pytest.param("```\n```py\n[x](missing.svg)\n```\n", id="info-string-does-not-close"),
            pytest.param("```\n[x](missing.svg)\n", id="unclosed-fence"),
            pytest.param("- item\n\n    ```\n    [x](missing.svg)\n    ```\n", id="fence-in-list-item"),
            pytest.param("- item\n\n      [example](missing.svg)\n", id="indented-code-in-list-item"),
            pytest.param("1. item\n\n       [example](missing.svg)\n", id="indented-code-in-numbered-item"),
            pytest.param("- item\n  - nested\n\n        [example](missing.svg)\n", id="indented-code-in-nested-item"),
            pytest.param("- item\n\n      first\n\n      [example](missing.svg)\n", id="indented-code-after-more-code"),
            pytest.param('```\n[x]: missing.svg "a `b`"\n```\n', id="definition-with-backticks-in-fence"),
            pytest.param("```\n[x]: missing.svg\n```\n", id="reference-definition-in-fence"),
            pytest.param("[^1]: missing note\n", id="footnote"),
            # CommonMark reads a one-word footnote body as a reference definition, but it is footnote prose.
            pytest.param("[^n]: LICENSE\n", id="single-word-footnote-naming-an-existing-file"),
            pytest.param("[^n]: missing\n", id="single-word-footnote-naming-a-missing-file"),
            pytest.param("[x]: missing words here\n", id="not-a-definition"),
        ],
    )
    def test_leaves_code_alone(self, rewriter: ModuleType, checkout: Path, text: str) -> None:
        """Link-like text that Markdown renders as code, footnotes and plain text keep their missing targets."""
        assert rewriter.absolutize(text, "org/repo", "abc123", checkout) == (text, [])

    @pytest.mark.parametrize(
        ("container", "construct"),
        [pytest.param(*cell, id="-".join(cell)) for cell in itertools.product(CONTAINERS, LINKS)],
    )
    def test_rewrites_each_link_in_each_container(
        self, rewriter: ModuleType, checkout: Path, container: str, construct: str
    ) -> None:
        """Every modeled link form is rewritten at the top level, in a list item and in a blockquote."""
        text, expected = (CONTAINERS[container](snippet) for snippet in LINKS[construct])
        assert rewriter.absolutize(text, "org/repo", "abc123", checkout)[0] == expected

    @pytest.mark.parametrize(
        ("container", "construct"),
        [pytest.param(*cell, id="-".join(cell)) for cell in itertools.product(CONTAINERS, NOT_LINKS)],
    )
    def test_leaves_code_comments_and_text_in_each_container(
        self, rewriter: ModuleType, checkout: Path, container: str, construct: str
    ) -> None:
        """Code, HTML comments and paragraph text keep their missing targets in every container."""
        text = CONTAINERS[container](NOT_LINKS[construct])
        assert rewriter.absolutize(text, "org/repo", "abc123", checkout) == (text, [])

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("> quote\n[x]: missing.svg\n", id="lazy-line-continues-the-quoted-paragraph"),
            pytest.param("> > ```\n> > [x](missing.svg)\n> > ```\n", id="fence-in-nested-blockquote"),
            pytest.param("> ```\n> > [x](missing.svg)\n> ```\n", id="quote-marker-inside-a-quoted-fence"),
            pytest.param("```\n> [x](missing.svg)\n```\n", id="quote-marker-inside-a-fence"),
            pytest.param("[x]:\n\nmissing.svg\n", id="definition-destination-after-a-blank-line"),
            pytest.param("[x](\n\nmissing.svg)\n", id="inline-destination-after-a-blank-line"),
            pytest.param("[x](\n- missing.svg)\n", id="inline-destination-on-a-new-list-item"),
            pytest.param("- item\n[x]: missing.svg\n", id="lazy-line-continues-a-list-item"),
            pytest.param("| a |\n|---|\n[x]: missing.svg\n", id="line-continues-a-table"),
        ],
    )
    def test_leaves_text_outside_links_alone(self, rewriter: ModuleType, checkout: Path, text: str) -> None:
        """Lazy quote lines, quoted fences and destinations cut off by a new block are not links."""
        assert rewriter.absolutize(text, "org/repo", "abc123", checkout) == (text, [])

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param(
                "> ```\n> code\n\n[License](LICENSE)\n",
                f"> ```\n> code\n\n[License]({BLOB}/LICENSE)\n",
                id="fence-ends-with-its-blockquote",
            ),
            pytest.param(
                "[a]: LICENSE\n[b]:\n  docs/assets/chart.svg\n",
                f"[a]: {BLOB}/LICENSE\n[b]:\n  {RAW}/docs/assets/chart.svg\n",
                id="consecutive-definitions",
            ),
            pytest.param(
                "> [a]: LICENSE\n> [b]:\n> docs/assets/chart.svg\n",
                f"> [a]: {BLOB}/LICENSE\n> [b]:\n> {RAW}/docs/assets/chart.svg\n",
                id="consecutive-definitions-in-a-blockquote",
            ),
            pytest.param("text\n\n---\n[x]: LICENSE\n", f"text\n\n---\n[x]: {BLOB}/LICENSE\n", id="after-a-rule"),
            pytest.param(
                "text\n\n* * *\n[x]: LICENSE\n", f"text\n\n* * *\n[x]: {BLOB}/LICENSE\n", id="after-a-star-rule"
            ),
            pytest.param(
                "Title\n=====\n[x]: LICENSE\n", f"Title\n=====\n[x]: {BLOB}/LICENSE\n", id="after-a-setext-heading"
            ),
            pytest.param(
                "<!-- links -->\n[x]: LICENSE\n", f"<!-- links -->\n[x]: {BLOB}/LICENSE\n", id="after-a-comment-line"
            ),
            pytest.param(
                "[a]: LICENSE\n<!-- c -->\n[b]: LICENSE\n",
                f"[a]: {BLOB}/LICENSE\n<!-- c -->\n[b]: {BLOB}/LICENSE\n",
                id="comment-between-definitions",
            ),
            pytest.param(
                '[a]: LICENSE\n"title"\n[b]: docs/assets/chart.svg\n',
                f'[a]: {BLOB}/LICENSE\n"title"\n[b]: {RAW}/docs/assets/chart.svg\n',
                id="title-on-its-own-line",
            ),
            pytest.param(
                '[a]: LICENSE "title"\n"more"\n[b]: missing.svg\n',
                f'[a]: {BLOB}/LICENSE "title"\n"more"\n[b]: missing.svg\n',
                id="text-after-a-titled-definition-ends-the-definitions",
            ),
            pytest.param(
                "<!--\n```\n-->\n[License](LICENSE)\n",
                f"<!--\n```\n-->\n[License]({BLOB}/LICENSE)\n",
                id="fence-marker-inside-a-comment-block",
            ),
        ],
    )
    def test_rewrites_around_blockquotes_and_definitions(
        self, rewriter: ModuleType, checkout: Path, text: str, expected: str
    ) -> None:
        """A quoted fence ends with its quote, and definitions that follow each other are all rewritten."""
        assert rewriter.absolutize(text, "org/repo", "abc123", checkout)[0] == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param(
                r"Example \<!-- [License](LICENSE) -->",
                rf"Example \<!-- [License]({BLOB}/LICENSE) -->",
                id="escaped-comment-opener",
            ),
            pytest.param(
                '[a](LICENSE "<!--") [b](LICENSE "-->")',
                f'[a]({BLOB}/LICENSE "<!--") [b]({BLOB}/LICENSE "-->")',
                id="comment-delimiters-in-inline-titles",
            ),
            pytest.param(
                r'[License](LICENSE "Say \"hello\"")',
                rf'[License]({BLOB}/LICENSE "Say \"hello\"")',
                id="escaped-quote-in-inline-title",
            ),
            pytest.param(
                '[License](LICENSE "title on\ntwo lines")',
                f'[License]({BLOB}/LICENSE "title on\ntwo lines")',
                id="multiline-inline-title",
            ),
            pytest.param(
                '[a]: LICENSE "<!--"\n[b]: LICENSE "-->"\n',
                f'[a]: {BLOB}/LICENSE "<!--"\n[b]: {BLOB}/LICENSE "-->"\n',
                id="comment-delimiters-in-reference-titles",
            ),
            pytest.param(
                '[a]: LICENSE\n"<!--"\n[b]: LICENSE\n"-->"\n',
                f'[a]: {BLOB}/LICENSE\n"<!--"\n[b]: {BLOB}/LICENSE\n"-->"\n',
                id="comment-delimiters-in-following-title-lines",
            ),
            pytest.param(
                "[x]( <missing.md> unfinished)\n",
                "[x]( <missing.md> unfinished)\n",
                id="unquoted-title-is-plain-text",
            ),
        ],
    )
    def test_respects_comment_delimiters_and_complete_link_syntax(
        self, rewriter: ModuleType, checkout: Path, text: str, expected: str
    ) -> None:
        """Rewrite rendered links and leave malformed link syntax unchanged."""
        assert rewriter.absolutize(text, "org/repo", "abc123", checkout)[0] == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("- [x]: LICENSE\n", f"- [x]: {BLOB}/LICENSE\n", id="definition-on-list-marker"),
            pytest.param(
                "1.  item\n\n    [x]: LICENSE\n",
                f"1.  item\n\n    [x]: {BLOB}/LICENSE\n",
                id="definition-indented-in-list",
            ),
            pytest.param("- > [x]: LICENSE\n", f"- > [x]: {BLOB}/LICENSE\n", id="definition-in-quote-on-list-marker"),
            pytest.param(
                "1.  item\n\n    > [x]: LICENSE\n",
                f"1.  item\n\n    > [x]: {BLOB}/LICENSE\n",
                id="definition-in-quote-indented-in-list",
            ),
            pytest.param("[two\nlines]: LICENSE\n", f"[two\nlines]: {BLOB}/LICENSE\n", id="multiline-reference-label"),
            pytest.param(
                '[x]: LICENSE "two\nlines"\n', f'[x]: {BLOB}/LICENSE "two\nlines"\n', id="multiline-reference-title"
            ),
            pytest.param("<a href='LICENSE'>x</a>", f"<a href='{BLOB}/LICENSE'>x</a>", id="single-quoted-attribute"),
            pytest.param("<a href=LICENSE>x</a>", f"<a href={BLOB}/LICENSE>x</a>", id="unquoted-attribute"),
            pytest.param('<a HREF="LICENSE">x</a>', f'<a HREF="{BLOB}/LICENSE">x</a>', id="uppercase-attribute"),
            pytest.param('<a href = "LICENSE">x</a>', f'<a href = "{BLOB}/LICENSE">x</a>', id="spaced-attribute"),
            pytest.param(
                "| ` | [x](LICENSE) | ` |\n|---|---|---|\n",
                f"| ` | [x]({BLOB}/LICENSE) | ` |\n|---|---|---|\n",
                id="backticks-in-different-table-cells",
            ),
            pytest.param(
                "| [a\\|b](LICENSE) |\n|---|\n",
                f"| [a\\|b]({BLOB}/LICENSE) |\n|---|\n",
                id="table-cell-with-escaped-pipe",
            ),
            pytest.param(
                "[x](LICENSE) and `[x](LICENSE)` and [x](LICENSE)",
                f"[x]({BLOB}/LICENSE) and `[x](LICENSE)` and [x]({BLOB}/LICENSE)",
                id="repeated-destinations-around-code",
            ),
            pytest.param(
                "[![x](docs/assets/chart.svg)](LICENSE)",
                f"[![x]({RAW}/docs/assets/chart.svg)]({BLOB}/LICENSE)",
                id="image-inside-link-label",
            ),
            pytest.param(
                '<a title=\'href="LICENSE"\' href="LICENSE">x</a>',
                f'<a title=\'href="LICENSE"\' href="{BLOB}/LICENSE">x</a>',
                id="only-rewrite-real-attributes",
            ),
            pytest.param(
                "![caption [x](missing.svg)](docs/assets/chart.svg)",
                f"![caption [x](missing.svg)]({RAW}/docs/assets/chart.svg)",
                id="link-in-image-alt-text",
            ),
            pytest.param(
                "[x][ref]\n\n[ref]: LICENSE\n[REF]: LICENSE\n",
                f"[x][ref]\n\n[ref]: {BLOB}/LICENSE\n[REF]: {BLOB}/LICENSE\n",
                id="reference-uses-stay-intact",
            ),
            pytest.param(
                '[x](LICENSE?x=&#41; "&amp;")',
                f'[x]({BLOB}/LICENSE?x=%29 "&amp;")',
                id="decoded-query-keeps-link-delimiters",
            ),
        ],
    )
    def test_parser_recognizes_links(self, rewriter: ModuleType, checkout: Path, text: str, expected: str) -> None:
        """Only destinations accepted by the Markdown and HTML parsers are replaced."""
        assert rewriter.absolutize(text, "org/repo", "abc123", checkout)[0] == expected

    @pytest.mark.parametrize(
        ("text", "filename", "expected"),
        [
            pytest.param("[x](&#69;.md)", "E.md", f"[x]({BLOB}/E.md)", id="inline-html-entity"),
            pytest.param("[x]: &#69;.md", "E.md", f"[x]: {BLOB}/E.md", id="reference-html-entity"),
            pytest.param(
                '<a href="&#69;.md">x</a>', "E.md", f'<a href="{BLOB}/E.md">x</a>', id="html-attribute-entity"
            ),
            pytest.param(r"[x](a\)b.md)", "a)b.md", f"[x]({BLOB}/a%29b.md)", id="backslash-escaped-parenthesis"),
            pytest.param("[x](a(b(c)).md)", "a(b(c)).md", f"[x]({BLOB}/a%28b%28c%29%29.md)", id="nested-parentheses"),
        ],
    )
    def test_parser_decodes_link_destinations(
        self, rewriter: ModuleType, checkout: Path, text: str, filename: str, expected: str
    ) -> None:
        """Look up the decoded file name and encode it for the output URL."""
        (checkout / filename).touch()
        assert rewriter.absolutize(text, "org/repo", "abc123", checkout)[0] == expected

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param('Write href="missing.svg" in prose.', id="prose-href"),
            pytest.param('Write src="missing.svg" in prose.', id="prose-src"),
            pytest.param("<pre>\n[x](missing.svg)\n</pre>\n", id="markdown-in-raw-html-block"),
            pytest.param("<!-- comment --> [x](missing.svg)\n", id="markdown-on-html-comment-line"),
            pytest.param("<!-- open comment\n\n[x](missing.svg)\n", id="unclosed-html-comment-block"),
            pytest.param("- > ```\n  > [x](missing.svg)\n  > ```\n", id="fence-in-quote-on-list-marker"),
            pytest.param('[x](\nmissing.svg "unfinished)\n', id="multiline-link-with-unclosed-title"),
            pytest.param("-     [x](missing.svg)\n", id="indented-code-on-list-marker"),
            pytest.param("There is no link ](missing.svg) here.", id="link-without-opening-bracket"),
            pytest.param(r"\[x](missing.svg)", id="escaped-opening-bracket"),
            pytest.param('`<img src="missing.svg">`', id="code-span-with-html"),
            pytest.param('```html\n<a href="missing.svg">x</a>\n```\n', id="fenced-code-with-html"),
            pytest.param('<!-- <a href="missing.svg">x</a> -->', id="html-tag-in-comment"),
            pytest.param('Text <script>"<img src=missing.svg>"</script>', id="html-tag-in-inline-script"),
            pytest.param(
                "[x](https://example.com) [x](//example.com) [x](mailto:x@y) [x](&#35;anchor)",
                id="absolute-and-anchor-destinations",
            ),
            pytest.param("| a ` |\n| [License](LICENSE) ` |\n", id="pipe-rows-without-table-delimiter"),
        ],
    )
    def test_parser_ignores_non_repository_links(self, rewriter: ModuleType, checkout: Path, text: str) -> None:
        """Keep inert syntax and external links byte-for-byte unchanged."""
        assert rewriter.absolutize(text, "org/repo", "abc123", checkout) == (text, [])

    def test_rejects_symlink_to_target_outside_checkout(self, rewriter: ModuleType, checkout: Path) -> None:
        """A relative link cannot point through a symlink to an existing external file."""
        outside = checkout.parent / "outside.svg"
        outside.write_text("<svg/>", encoding="utf-8")
        (checkout / "asset.svg").symlink_to(outside)
        with pytest.raises(FileNotFoundError, match="README links to"):
            rewriter.absolutize("![Asset](asset.svg)", "org/repo", "abc123", checkout)

    def test_rewrites_destination_with_balanced_parentheses(self, rewriter: ModuleType, checkout: Path) -> None:
        """A bare destination may hold balanced parentheses, which belong to the path."""
        (checkout / "docs" / "assets" / "chart(1).svg").write_text("<svg/>")
        text = "![x](docs/assets/chart(1).svg)\n"
        expected = f"![x]({RAW}/docs/assets/chart%281%29.svg)\n"
        assert rewriter.absolutize(text, "org/repo", "abc123", checkout)[0] == expected

    @pytest.mark.parametrize(
        ("name", "written"),
        [
            pytest.param("a)b.md", "a%29b.md", id="closing-parenthesis"),
            pytest.param("a(b.md", "a%28b.md", id="opening-parenthesis"),
            pytest.param("a&copy;b.md", "a%26copy%3Bb.md", id="character-reference"),
        ],
    )
    def test_keeps_markdown_syntax_escaped(self, rewriter: ModuleType, checkout: Path, name: str, written: str) -> None:
        """A character that is syntax around a destination stays escaped in the rewritten URL."""
        (checkout / "docs" / name).write_text("x")
        expected = f"[x]({BLOB}/docs/{written})"
        assert rewriter.absolutize(f"[x](docs/{written})", "org/repo", "abc123", checkout)[0] == expected

    def test_finds_a_percent_encoded_destination(self, rewriter: ModuleType, checkout: Path) -> None:
        """A destination written with percent escapes names the decoded file and keeps its escapes in the URL."""
        (checkout / "docs" / "assets" / "a b.svg").write_text("<svg/>")
        text = "![x](docs/assets/a%20b.svg)\n"
        assert rewriter.absolutize(text, "org/repo", "abc123", checkout)[0] == f"![x]({RAW}/docs/assets/a%20b.svg)\n"

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("![x](docs/assets/chart%2Esvg)", id="escaped-suffix"),
            pytest.param("![x](docs/%61ssets/chart.svg)", id="escaped-letter"),
            pytest.param("![x](docs/../docs/assets/chart.svg)", id="parent-segment-inside-checkout"),
        ],
    )
    def test_rewrites_to_the_file_it_checked(self, rewriter: ModuleType, checkout: Path, text: str) -> None:
        """The URL names the decoded, normalised file the existence check found, with the route of its suffix."""
        expected = f"![x]({RAW}/docs/assets/chart.svg)"
        assert rewriter.absolutize(text, "org/repo", "abc123", checkout)[0] == expected

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("[x](%2Fdev%2Fnull)", id="escaped-absolute-path"),
            pytest.param("[x](%2E%2E)", id="escaped-parent"),
            pytest.param("[x](docs/../..)", id="parent-of-checkout"),
        ],
    )
    def test_path_outside_the_checkout_raises(self, rewriter: ModuleType, checkout: Path, text: str) -> None:
        """A destination that leaves the checkout aborts even though the place it names exists."""
        with pytest.raises(FileNotFoundError, match="README links to"):
            rewriter.absolutize(text, "org/repo", "abc123", checkout)

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("![x](docs/assets/gone%20chart.svg)", id="percent-encoded"),
            pytest.param("![x](docs/assets/gone.svg)", id="inline"),
            pytest.param("[x]: docs/assets/gone.svg", id="reference"),
            pytest.param("[x](<docs/assets/gone.svg>)", id="angle-bracket"),
            pytest.param("[x]:\n  docs/assets/gone.svg", id="definition-destination-on-next-line"),
            pytest.param("> ![x](docs/assets/gone.svg)", id="in-blockquote"),
        ],
    )
    def test_missing_target_raises(self, rewriter: ModuleType, checkout: Path, text: str) -> None:
        """A path that does not exist aborts instead of publishing a broken link."""
        with pytest.raises(FileNotFoundError, match="gone"):
            rewriter.absolutize(text, "org/repo", "abc123", checkout)


@pytest.fixture
def readme_mirror(rewriter: ModuleType, tmp_path: Path) -> tuple[str, Path]:
    """Return the real README text and a root holding an empty file for each relative path it names.

    The rewrite is checked against the real README text, not against whichever files the test host ships:
    the Modal GPU image leaves out `.modal`, so a link into it would fail there for a reason unrelated to the rewrite.
    """
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    pattern = r'(?:src|href)="([^"]+)"|\]\(([^)\s]+)\)|^ {0,3}\[[^\]^][^\]]*\]:[ \t]*<?([^\s<>]+)'
    for html_target, markdown_target, reference_target in re.findall(pattern, text, flags=re.MULTILINE):
        target = html_target or markdown_target or reference_target
        if rewriter.is_relative(target):
            stub = tmp_path / target.removeprefix("./").split("#", 1)[0].split("?", 1)[0]
            stub.parent.mkdir(parents=True, exist_ok=True)
            stub.touch()
    return text, tmp_path


def _relative_links(rewriter: ModuleType, markdown: str) -> list[str]:
    """Find relative link targets outside code with a plain scan that does not use the script's Markdown model."""
    plain = re.sub(r"^ {0,3}(`{3,}|~{3,}).*?^ {0,3}\1[ \t]*$", "", markdown, flags=re.MULTILINE | re.DOTALL)
    plain = re.sub(r"(?<!`)(`+)(?!`).+?(?<!`)\1(?!`)", "", plain)
    pattern = r'(?:src|href)="([^"]+)"|\]\(\s*<?([^)\s>]+)|^ {0,3}\[[^\]^][^\]]*\]:\s*<?([^\s<>]+)'
    found = [next(t for t in groups if t) for groups in re.findall(pattern, plain, flags=re.MULTILINE)]
    return [target for target in found if rewriter.is_relative(target)]


class TestRepositoryReadme:
    def test_link_scan_skips_code(self, rewriter: ModuleType) -> None:
        """The scan used on the real README ignores links shown as code and still reports a rendered one."""
        markdown = "Write `[a](b.md)` or ``[c](d.md)``.\n\n```md\n[e](f.md)\n```\n\n[g](h.md)\n"
        assert _relative_links(rewriter, markdown) == ["h.md"]

    @pytest.mark.skipif(
        not (REPO_ROOT / ".modal").is_dir(), reason="a stripped copy of the checkout, such as the Modal GPU image"
    )
    def test_every_relative_path_exists(self, rewriter: ModuleType) -> None:
        """Every relative image and link in the real README names a file in the checkout."""
        text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        assert rewriter.absolutize(text, "Borda/torch-hungarian", "abc123", REPO_ROOT)[1]

    def test_no_relative_path_survives(self, rewriter: ModuleType, readme_mirror: tuple[str, Path]) -> None:
        """Every relative image and link in the real README is rewritten."""
        text, root = readme_mirror
        rewritten, replaced = rewriter.absolutize(text, "Borda/torch-hungarian", "abc123", root)
        # A scan independent of the script's Markdown model, so a link the model skips shows up here.
        assert _relative_links(rewriter, rewritten) == []
        assert replaced

    @pytest.mark.parametrize("name", ["linear-assignment", "hungarian-steps", "cpu-vs-triton", "backend-selection"])
    def test_illustrations_resolve_to_the_commit(
        self, rewriter: ModuleType, readme_mirror: tuple[str, Path], name: str
    ) -> None:
        """Each README illustration is pinned to the built commit on raw.githubusercontent.com."""
        text, root = readme_mirror
        rewritten, _ = rewriter.absolutize(text, "Borda/torch-hungarian", "abc123", root)
        url = f"https://raw.githubusercontent.com/Borda/torch-hungarian/abc123/docs/assets/{name}.svg"
        assert f'src="{url}"' in rewritten


class TestCommandLine:
    def test_rewrites_in_place(self, checkout: Path) -> None:
        """The README is rewritten in place against the commit."""
        readme = checkout / "README.md"
        readme.write_text("![chart](docs/assets/chart.svg)\n", encoding="utf-8")
        run_cli(readme).check_returncode()
        assert readme.read_text(encoding="utf-8") == f"![chart]({RAW}/docs/assets/chart.svg)\n"

    def test_missing_target_exits_nonzero(self, checkout: Path) -> None:
        """A dangling relative path fails the run and leaves the README untouched."""
        readme = checkout / "README.md"
        readme.write_text("![chart](docs/assets/gone.svg)\n", encoding="utf-8")
        result = run_cli(readme)
        assert (result.returncode, readme.read_text(encoding="utf-8")) == (1, "![chart](docs/assets/gone.svg)\n")

    def test_ambiguous_source_exits_nonzero(self, checkout: Path) -> None:
        """A rendered cell repeated verbatim inside a code span has an ambiguous source match."""
        readme = checkout / "README.md"
        original = b"[one](LICENSE)\n\n| [x](LICENSE) | `[x](LICENSE)` |\n|---|---|\n"
        readme.write_bytes(original)
        result = run_cli(readme)
        assert result.returncode == 1
        assert "cannot locate destination 'LICENSE' unambiguously on README line 3" in result.stderr
        assert readme.read_bytes() == original

    def test_preserves_line_endings(self, checkout: Path) -> None:
        """Normalize line endings only for parsing so the CLI changes just the destination."""
        readme = checkout / "README.md"
        readme.write_bytes(b"Title\r\n\r> [x](\r\n> LICENSE)\r")
        run_cli(readme).check_returncode()
        assert readme.read_bytes() == f"Title\r\n\r> [x](\r\n> {BLOB}/LICENSE)\r".encode()
