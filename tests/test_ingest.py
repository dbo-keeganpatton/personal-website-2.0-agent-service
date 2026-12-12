from pathlib import Path

import pytest

from site_agent.ingest import find_pii, ingest, jsx_to_markdown, parse_js_array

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
    assert p["id"] == 1.0 and p["link"] == "https://example.com/w"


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
    ["write to me@example.com", "call 555-123-4567 now", "call (555) 123-4567", "I live at 1234 Elm Street"],
)
def test_hard_pii_is_blocked(text: str) -> None:
    assert any(f.level == "block" for f in find_pii(text))


@pytest.mark.parametrize(
    "text", ["my salary was low", "my wife and kids", "I had $300 to my name", "my parents' house"]
)
def test_soft_pii_is_flagged_for_review(text: str) -> None:
    assert any(f.level == "review" for f in find_pii(text))


def test_ordinary_text_has_no_findings() -> None:
    assert find_pii("Keegan builds data pipelines with Scala, Spark and Airflow since 2021.") == []


def test_committed_knowledge_has_no_blocking_pii() -> None:
    """Guard on the real generated knowledge base: the agent may repeat anything in here."""
    root = Path(__file__).parent.parent / "knowledge"
    for path in root.rglob("*.md"):
        blocking = [f for f in find_pii(path.read_text()) if f.level == "block"]
        assert not blocking, f"{path}: {blocking}"
