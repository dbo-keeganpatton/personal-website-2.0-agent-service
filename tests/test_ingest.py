from pathlib import Path

import pytest

from site_agent.ingest import (
    build_docs,
    ingest,
    is_reviewed,
    jsx_to_markdown,
    load_reviewed,
    parse_js_array,
)
from site_agent.pii import Finding, find_pii

JOBS_TSX = """
import ScrollReveal from './ScrollReveal'
// a comment
const jobs = [
    {
        start: '2025', end: null,
        company: 'Acme',
        role: 'Engineer',
        description:
            'Builds things. ' +
            'It\\'s fun.',
        tech: ['Python', 'SQL'],
    },
]
export default function Jobs() { return null }
"""

PROJECTS_TSX = """
const projects: {
    id: 1
    link?: string
}[] = [
    { id: 1, category: 'Web', name: 'Widget', description: 'A widget.', tech: ['Go'], link: 'https://example.com/w' },
]
"""

MODAL_TSX = """
export default function Project1Content() {
    return (
        <>
            <h2 className="x">Widget &amp; Co</h2>
            {/* a comment */}
            <div>
                <h3 className="y">Purpose</h3>
                <hr className="z" />
                <p className="p">
                    It&apos;s a widget
                    that spans lines.
                </p>
                <iframe src="https://example.com" />
                <img src="/a.png" alt="A diagram" className="r" />
                <ol><li>One</li><li>Two</li></ol>
                <a href="https://example.com">View it</a>
            </div>
        </>
    )
}
"""

SIDEBAR_TSX = """
{/* ── Bio ─────────── */}
<p className="text-slate-500">
    I build widgets &amp; more.
</p>
<Link href="https://github.com/someone">GitHub</Link>
<Link href="https://www.linkedin.com/in/someone/">LinkedIn</Link>
"""


@pytest.fixture
def site(tmp_path: Path) -> Path:
    (tmp_path / "components").mkdir()
    (tmp_path / "posts").mkdir()
    (tmp_path / "components/Jobs.tsx").write_text(JOBS_TSX)
    (tmp_path / "components/Projects.tsx").write_text(PROJECTS_TSX)
    (tmp_path / "components/Project1.tsx").write_text(MODAL_TSX)
    (tmp_path / "components/Sidebar.tsx").write_text(SIDEBAR_TSX)
    (tmp_path / "posts/hello.md").write_text(
        '---\ntitle: "Hello"\ndate: "2026-01-02"\ntags: ["a", "b"]\n---\n\nBody ![pic](/x/y.png) text.\n'
    )
    return tmp_path


def test_parse_js_array_handles_concat_escapes_null_and_comments() -> None:
    (job,) = parse_js_array(JOBS_TSX, "jobs")
    assert job["description"] == "Builds things. It's fun."
    assert job["end"] is None and job["tech"] == ["Python", "SQL"]


def test_parse_js_array_with_type_annotation() -> None:
    (p,) = parse_js_array(PROJECTS_TSX, "projects")
    assert p["id"] == 1 and p["link"] == "https://example.com/w"


def test_parse_js_array_fails_loudly() -> None:
    with pytest.raises(ValueError, match="could not find"):
        parse_js_array("const other = []", "jobs")
    with pytest.raises(ValueError, match="unsupported JS"):
        parse_js_array("const jobs = [{ a: `template` }]", "jobs")


def test_jsx_to_markdown() -> None:
    title, md = jsx_to_markdown(MODAL_TSX)
    assert title == "Widget & Co"
    assert md == "## Purpose\n\nIt's a widget that spans lines.\n\n(Image: A diagram)\n\n- One\n- Two"


def test_jsx_expressions_fail_loudly() -> None:
    with pytest.raises(ValueError, match="unsupported JSX"):
        jsx_to_markdown("function C() { return (<p>{value}</p>) }")


def test_ingest_writes_expected_docs(site: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    out = tmp_path_factory.mktemp("knowledge")
    (out / "README.md").write_text("keep me")
    (out / "projects").mkdir()
    (out / "projects/stale.md").write_text("old")
    ingest(site, out)
    assert (out / "README.md").read_text() == "keep me"  # never touches non-generated files
    assert not (out / "projects/stale.md").exists()  # regenerated dirs are replaced
    assert "Engineer at Acme (2025 - Present)" in (out / "experience/2025-acme-engineer.md").read_text()
    project = (out / "projects/widget.md").read_text()
    assert "Link: https://example.com/w" in project and "## Purpose" in project
    post = (out / "posts/hello.md").read_text()
    assert "(Image: pic)" in post and "/x/y.png" not in post and "Tags: a, b" in post
    assert "github.com/someone" in (out / "contact.md").read_text()
    assert "I build widgets & more." in (out / "about.md").read_text()


def test_ingest_site_is_read_only_and_blocking_pii_writes_nothing(
    site: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    (site / "posts/leak.md").write_text(
        '---\ntitle: "x"\ndate: "d"\ntags: []\n---\n\nEmail me at someone@example.com\n'
    )
    out = tmp_path_factory.mktemp("knowledge")
    before = sorted(p.name for p in site.rglob("*"))
    with pytest.raises(ValueError, match="blocking PII"):
        ingest(site, out)
    assert list(out.iterdir()) == []  # nothing written
    assert sorted(p.name for p in site.rglob("*")) == before  # site untouched


@pytest.mark.parametrize(
    "text",
    [
        "write to me@example.com",
        "call 555-123-4567 now",
        "call (555) 123-4567",
        "call (555)123-4567",
        "call 5551234567",
        "I live at 1234 Elm Street",
        "1234 elm st",
        "77 Sunset Pkwy",
        "PO Box 123",
    ],
)
def test_hard_pii_is_blocked(text: str) -> None:
    assert any(f.level == "block" for f in find_pii(text))


@pytest.mark.parametrize(
    "text",
    [
        "my salary was low",
        "my wife and kids",
        "I had $300 to my name",
        "my parents' house",
        "keegan [at] gmail dot com",
        "Springfield, MO 65801",
        "I make six figures",
        "my partner and my uncle",
    ],
)
def test_soft_pii_is_flagged_for_review(text: str) -> None:
    assert any(f.level == "review" for f in find_pii(text))


def test_ordinary_text_has_no_findings() -> None:
    assert find_pii("Keegan builds data pipelines with Scala, Spark and Airflow since 2021.") == []


def test_npm_style_references_are_not_emails() -> None:
    assert not [f for f in find_pii("Built with react@18.2.0 and next@16.0.7") if f.level == "block"]


def test_committed_knowledge_has_no_blocking_pii() -> None:
    """Guard on the real generated knowledge base: the agent may repeat anything in here."""
    root = Path(__file__).parent.parent / "knowledge"
    for path in root.rglob("*.md"):
        blocking = [f for f in find_pii(path.read_text()) if f.level == "block"]
        assert not blocking, f"{path}: {blocking}"


def test_reviewed_allowlist_is_case_insensitive_and_scoped(tmp_path: Path) -> None:
    allow = tmp_path / "r.txt"
    allow.write_text("# comment\nposts/a.md | income/salary | rent   # trailing comment\n")
    reviewed = load_reviewed(allow)
    f = Finding("review", "income/salary", "the Rent is due")
    assert is_reviewed("posts/a.md", f, reviewed)
    assert not is_reviewed("posts/b.md", f, reviewed)  # other files are not covered
    assert not is_reviewed("posts/a.md", Finding("review", "family", "the Rent is due"), reviewed)  # nor other rules
    allow.write_text("only | two\n")
    with pytest.raises(ValueError, match="expected"):
        load_reviewed(allow)


def test_ingest_returns_only_unreviewed_findings(site: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    (site / "posts/money.md").write_text('---\ntitle: "m"\ndate: "d"\ntags: []\n---\n\nI had $300 to my name\n')
    out = tmp_path_factory.mktemp("knowledge")
    assert [r.rule for _, r in ingest(site, out)] == ["dollar amount"]
    assert ingest(site, out, {("posts/money.md", "dollar amount", "$300")}) == []


def test_drafts_are_skipped_and_missing_title_falls_back_to_filename(site: Path) -> None:
    (site / "posts/wip.md").write_text('---\ntitle: "Secret"\ndraft: true\n---\n\nunpublished\n')
    (site / "posts/untitled.md").write_text('---\ndate: "2026-01-01"\n---\n\nbody\n')
    docs = build_docs(site)
    assert "posts/wip.md" not in docs and "Secret" not in "".join(docs.values())
    assert docs["posts/untitled.md"].startswith("# untitled")


def test_hostile_or_colliding_names_cannot_escape_or_overwrite(site: Path) -> None:
    (site / "components/Jobs.tsx").write_text(JOBS_TSX.replace("'2025'", "'../../x'"))
    assert not any(".." in path for path in build_docs(site))  # slugified: no path traversal
    (site / "components/Jobs.tsx").write_text(JOBS_TSX)
    (site / "posts/Hello!.md").write_text('---\ntitle: "dup"\ndate: "d"\ntags: []\n---\nx\n')
    with pytest.raises(ValueError, match="duplicate"):
        build_docs(site)


def test_failed_ingest_leaves_existing_knowledge_intact(site: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    out = tmp_path_factory.mktemp("knowledge")
    ingest(site, out)
    (site / "components/Project1.tsx").write_text("function C() { return (<p>{broken}</p>) }")
    with pytest.raises(ValueError):
        ingest(site, out)
    assert (out / "projects/widget.md").exists()  # the previous good knowledge base survives
    assert not any(p.name.startswith(".ingest-") for p in out.iterdir())  # staging dir cleaned up


@pytest.mark.parametrize(
    "src",
    [
        "const jobs = [{ a: '\\u0041' }]",  # unsupported escape
        "const jobs = [{ a: 1 b: 2 }]",  # missing comma
        "const jobs = [{ a: 'x' + y }]",  # concatenating a variable
        "const jobs = [{ a: 'x\\",  # dangling backslash
    ],
)
def test_parser_rejects_syntax_it_does_not_understand(src: str) -> None:
    with pytest.raises(ValueError):
        parse_js_array(src, "jobs")


def test_parser_ignores_commented_out_declarations() -> None:
    src = "// const jobs = [{ a: 'old' }]\nconst jobs = [{ a: 'new' }]"
    assert parse_js_array(src, "jobs") == [{"a": "new"}]


@pytest.mark.parametrize(
    "src",
    [
        "function C() { return (<p>See <a href='x'>this</a>.</p>) }",
        "function C() { return (<div><h2>A</h2><h2>B</h2></div>) }",
    ],
)
def test_jsx_constructs_that_would_lose_text_fail_loudly(src: str) -> None:
    with pytest.raises(ValueError):
        jsx_to_markdown(src)


def test_jsx_br_separates_words() -> None:
    _, md = jsx_to_markdown("function C() { return (<p>one.<br />two</p>) }")
    assert "one." in md and "two" in md and "one.two" not in md
