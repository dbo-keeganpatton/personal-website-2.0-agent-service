"""Ingest: turn the personal site's source (TSX components + markdown posts) into `knowledge/` markdown.

Reads the site repo READ-ONLY. Parsers are deliberately strict: if the site's code changes shape, ingest raises
instead of silently producing empty knowledge. Output is scanned for PII before anything is written.

Output layout (all generated, safe to delete and regenerate):
    knowledge/about.md  contact.md  experience/<job>.md  projects/<project>.md  posts/<post>.md
"""

import html
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

GENERATED = ("about.md", "contact.md", "experience", "projects", "posts")  # the only paths ingest may delete
SITE_URL = "https://keeganpatton.dev"

# --------------------------------------------------------------------------------------- JS literal parsing


class _Scanner:
    """Parses the JS literal subset the site's data arrays use: strings (with `+`), numbers, null, arrays, objects."""

    def __init__(self, src: str, i: int = 0) -> None:
        self.s, self.i = src, i

    def ws(self) -> None:
        while self.i < len(self.s):
            if self.s[self.i].isspace():
                self.i += 1
            elif self.s.startswith("//", self.i):
                end = self.s.find("\n", self.i)
                self.i = len(self.s) if end == -1 else end
            elif self.s.startswith("/*", self.i):
                self.i = self.s.index("*/", self.i) + 2
            else:
                break

    def peek(self) -> str:
        self.ws()
        return self.s[self.i] if self.i < len(self.s) else ""

    def expect(self, ch: str) -> None:
        if self.peek() != ch:
            raise ValueError(f"expected {ch!r} at offset {self.i}, found {self.s[self.i : self.i + 20]!r}")
        self.i += 1

    def string(self) -> str:
        self.ws()
        quote = self.s[self.i] if self.i < len(self.s) else ""
        if quote not in ("'", '"'):
            raise ValueError(f"expected a string literal at offset {self.i}, found {self.s[self.i : self.i + 20]!r}")
        self.i += 1
        out: list[str] = []
        while self.i < len(self.s):
            c = self.s[self.i]
            if c == "\\":
                nxt = self.s[self.i + 1] if self.i + 1 < len(self.s) else ""
                if not nxt or nxt in "ux0123456789":
                    raise ValueError(f"unsupported escape sequence at offset {self.i}")
                out.append({"n": "\n", "t": "\t"}.get(nxt, nxt))
                self.i += 2
            elif c == quote:
                self.i += 1
                return "".join(out)
            else:
                out.append(c)
                self.i += 1
        raise ValueError("unterminated string")

    def value(self) -> object:
        c = self.peek()
        if c in ("'", '"'):
            text = self.string()
            while self.peek() == "+":  # 'a' + 'b' concatenation
                self.i += 1
                self.ws()
                text += self.string()
            return text
        if c == "[":
            self.i += 1
            items: list[object] = []
            while self.peek() != "]":
                items.append(self.value())
                self._comma_or("]")
            self.i += 1
            return items
        if c == "{":
            return self.obj()
        m = re.compile(r"-?\d+(?:\.\d+)?|null|true|false").match(self.s, self.i)
        if not m:
            raise ValueError(f"unsupported JS syntax at offset {self.i}: {self.s[self.i : self.i + 30]!r}")
        self.i = m.end()
        literals: dict[str, object] = {"null": None, "true": True, "false": False}
        if m.group() in literals:
            return literals[m.group()]
        return float(m.group()) if "." in m.group() else int(m.group())

    def obj(self) -> dict[str, object]:
        self.expect("{")
        out: dict[str, object] = {}
        while self.peek() != "}":
            self.ws()
            if self.s[self.i] in ("'", '"'):
                key = self.string()
            else:
                m = re.compile(r"[A-Za-z_]\w*").match(self.s, self.i)
                if not m:
                    raise ValueError(f"expected object key at offset {self.i}")
                key, self.i = m.group(), m.end()
            self.expect(":")
            out[key] = self.value()
            self._comma_or("}")
        self.i += 1
        return out

    def _comma_or(self, closer: str) -> None:
        """Between items we need a comma or the closing bracket; anything else is a syntax we don't understand."""
        if self.peek() == ",":
            self.i += 1
        elif self.peek() != closer:
            raise ValueError(f"expected ',' or {closer!r} at offset {self.i}, found {self.s[self.i : self.i + 20]!r}")


def parse_js_array(src: str, var: str) -> list[dict[str, object]]:
    """Find `const <var> ... = [ {...}, ... ]` and return the objects."""
    m = re.search(rf"^[ \t]*(?:export\s+)?const\s+{re.escape(var)}\b[^=]*=\s*\[", src, flags=re.M)
    if not m:
        raise ValueError(f"could not find `const {var} = [` in source")
    value = _Scanner(src, m.end() - 1).value()
    if not isinstance(value, list) or not value or not all(isinstance(v, dict) for v in value):
        raise ValueError(f"`{var}` parsed to an empty or non-object list")
    return value  # type: ignore[return-value]


def _require(obj: dict[str, object], *keys: str) -> None:
    missing = [k for k in keys if k not in obj]
    if missing:
        raise ValueError(f"expected keys {missing} missing from {obj}")


# ---------------------------------------------------------------------------------------------- JSX -> text


def jsx_to_markdown(src: str) -> tuple[str, str]:
    """Extract (h2 title, markdown body) from a simple presentational JSX component. Raises on `{expressions}`."""
    if "return (" not in src:
        raise ValueError("no `return (` found in component")
    body = src.split("return (", 1)[1].rsplit(")", 1)[0]  # drop the function's closing `)` and `}`
    body = re.sub(r"\{/\*.*?\*/\}", "", body, flags=re.S)
    body = re.sub(r"<iframe\b.*?(?:/>|</iframe>)", "", body, flags=re.S)
    for para in re.findall(r"<p\b[^>]*>(.*?)</p>", body, flags=re.S):
        if re.search(r"<a\b", para):
            raise ValueError("inline link inside a paragraph: its text would be lost; extend jsx_to_markdown")
    body = re.sub(r"<a\b.*?</a>", "", body, flags=re.S)  # standalone CTA buttons ("View on GitHub"): not content
    body = re.sub(r"<br\s*/?>", "\x00", body)
    body = re.sub(r'<img\b[^>]*?alt="([^"]*)"[^>]*/>', "\x00(Image: \\1)\x00", body, flags=re.S)
    if len(re.findall(r"<h2\b", body)) > 1:
        raise ValueError("more than one <h2> in a component; extend jsx_to_markdown")
    title_m = re.search(r"<h2\b[^>]*>(.*?)</h2>", body, flags=re.S)
    title = " ".join(html.unescape(title_m.group(1)).split()) if title_m else ""
    body = re.sub(r"<h2\b.*?</h2>", "", body, flags=re.S)
    body = re.sub(r"<h3\b[^>]*>(.*?)</h3>", "\x00## \\1\x00", body, flags=re.S)
    body = re.sub(r"<li\b[^>]*>(.*?)</li>", "\x00- \\1\x00", body, flags=re.S)
    body = re.sub(r"</?(?:p|div|ol|ul|hr|section|h[1-6]|blockquote|table|tr|td|th|pre)\b[^>]*>", "\x00", body)
    body = re.sub(r"</?>", "\x00", body)  # fragments <> </>
    body = re.sub(r"<[^>]+>", "", body)  # remaining inline tags (span, strong, ...): keep their text
    if re.search(r"[{}]", body):
        raise ValueError(f"unsupported JSX expression left in text: {re.search(r'[{}].{0,30}', body)}")
    blocks = [" ".join(html.unescape(b).split()) for b in body.split("\x00")]
    text = ""
    prev = ""
    for b in filter(None, blocks):
        sep = "" if not text else ("\n" if b.startswith("- ") and prev.startswith("- ") else "\n\n")
        text += sep + b
        prev = b
    return title, text


# ------------------------------------------------------------------------------------------------- PII scan


@dataclass(frozen=True)
class Finding:
    level: str  # "block" (never written) or "review" (written, reported to the owner)
    rule: str
    snippet: str


_HARD = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}"),  # a letters-only TLD, so `react@18.2.0` is not an email
    "phone": re.compile(r"(?<!\d)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}(?!\d)"),
    "street address": re.compile(
        r"\b\d{1,5}\s+(?:[A-Za-z][\w.]*\s+){1,3}(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Boulevard|Dr|Drive|Ln|Lane|Ct|Court|"
        r"Way|Cir|Circle|Pkwy|Parkway|Trl|Trail|Hwy|Highway|Pl|Place)\b\.?",
        re.I,
    ),
    "po box": re.compile(r"\bP\.?\s?O\.?\s?Box\s+\d+", re.I),
}
_SOFT = {
    "obfuscated contact": re.compile(r"\[at\]|\(at\)|\bat\b[^.\n]{1,30}\bdot\b|\bzip\b|\b[A-Z]{2}\s\d{5}\b", re.I),
    "income/salary": re.compile(
        r"\b(?:salary|income|wages?|paycheck|net worth|earn(?:s|ed|ing)?|compensation|bonus|mortgage|rent|"
        r"six figures|\d+k a year|\d+k/yr|raise|paid)\b",
        re.I,
    ),
    "family": re.compile(
        r"\b(?:wife|husband|spouse|girlfriend|boyfriend|fianc[ée]e?|married|son|daughter|kids?|children|"
        r"mother|father|mom|dad|parents?|brother|sister|family|partner|grand(?:ma|pa|mother|father)|uncle|aunt|cousin|"
        r"niece|nephew|baby|pregnan\w*)\b",
        re.I,
    ),
    "dollar amount": re.compile(r"\$\s?\d"),
    "location": re.compile(r"\b(?:lives? in|moved to|my (?:house|apartment|home))\b", re.I),
}


def find_pii(text: str) -> list[Finding]:
    found = [Finding("block", r, m.group()) for r, p in _HARD.items() for m in p.finditer(text)]
    for rule, pat in _SOFT.items():
        for m in pat.finditer(text):
            lo, hi = max(0, m.start() - 40), min(len(text), m.end() + 40)
            found.append(Finding("review", rule, text[lo:hi].replace("\n", " ")))
    return found


# --------------------------------------------------------------------------------------------- site -> docs


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _fm(raw: str) -> tuple[dict[str, object], str]:
    m = re.match(r"---\n(.*?)\n---\n(.*)", raw, flags=re.S)
    if not m:
        raise ValueError("post has no front matter")
    meta: dict[str, object] = {}
    for line in m.group(1).splitlines():
        k, _, v = line.partition(":")
        v = v.strip()
        meta[k.strip()] = re.findall(r'"([^"]*)"', v) if v.startswith("[") else v.strip('"')
    return meta, m.group(2).strip()


def _add(docs: dict[str, str], path: str, text: str) -> None:
    """Add a doc, refusing empty slugs (`projects/.md`) and silent overwrites from duplicate slugs."""
    if path.rsplit("/", 1)[-1] in (".md", "") or path in docs:
        raise ValueError(f"bad or duplicate knowledge path {path!r}")
    docs[path] = text


def build_docs(site: Path) -> dict[str, str]:
    """Return {relative path: markdown} for the whole knowledge base."""
    docs: dict[str, str] = {}
    sidebar = (site / "components/Sidebar.tsx").read_text(encoding="utf-8")

    bio_m = re.search(r"\{/\* ── Bio.*?<p\b[^>]*>(.*?)</p>", sidebar, flags=re.S)
    if not bio_m:
        raise ValueError("could not find the bio paragraph in Sidebar.tsx")
    docs["about.md"] = f"# About Keegan Patton\n\n{' '.join(html.unescape(bio_m.group(1)).split())}\n"

    github = re.search(r'href="(https://github\.com/[^"]+)"', sidebar)
    linkedin = re.search(r'href="(https://www\.linkedin\.com/in/[^"]+)"', sidebar)
    if not (github and linkedin):
        raise ValueError("could not find GitHub/LinkedIn links in Sidebar.tsx")
    docs["contact.md"] = (
        "# Contact Keegan\n\n"
        f"The best way to reach Keegan is the contact form on his website ({SITE_URL}): "
        "use the 'Get in touch' button.\n\n"
        f"- GitHub: {github.group(1)}\n- LinkedIn: {linkedin.group(1)}\n- Blog: {SITE_URL}/blog\n"
    )

    for job in parse_js_array((site / "components/Jobs.tsx").read_text(encoding="utf-8"), "jobs"):
        _require(job, "start", "company", "role", "description", "tech")
        end = job.get("end") or "Present"
        head = f"{job['role']} at {job['company']} ({job['start']} - {end})"
        tech = ", ".join(job["tech"])  # type: ignore[arg-type]
        slug = slugify(f"{job['start']}-{job['company']}-{job['role']}")
        _add(docs, f"experience/{slug}.md", f"# {head}\n\n{job['description']}\n\nTechnologies: {tech}\n")

    projects = parse_js_array((site / "components/Projects.tsx").read_text(encoding="utf-8"), "projects")
    for p in projects:
        _require(p, "id", "name", "category", "description", "tech")
        pid = int(p["id"])  # type: ignore[call-overload]
        modal_title, modal = jsx_to_markdown((site / f"components/Project{pid}.tsx").read_text(encoding="utf-8"))
        parts = [f"# {p['name']}", f"Category: {p['category']}"]
        if modal_title and modal_title != p["name"]:
            parts.append(f"Also called: {modal_title}")
        parts += [str(p["description"]), f"Technologies: {', '.join(p['tech'])}"]  # type: ignore[arg-type]
        if p.get("link"):
            parts.append(f"Link: {p['link']}")
        _add(docs, f"projects/{slugify(str(p['name']))}.md", "\n\n".join(parts) + "\n\n" + modal + "\n")

    for post in sorted((site / "posts").glob("*.md")):
        meta, body = _fm(post.read_text(encoding="utf-8"))
        if str(meta.get("draft", "")).lower() == "true":
            continue  # the site has no draft concept today; this is future-proofing against leaking unpublished posts
        body = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"(Image: \1)", body)  # keep alt text, drop paths
        tags = ", ".join(meta.get("tags", []))  # type: ignore[arg-type]
        title = meta.get("title") or post.stem  # same fallback as the site
        _add(
            docs,
            f"posts/{slugify(post.stem)}.md",
            f"# {title}\n\nBlog post, published {meta.get('date', '')}. Tags: {tags}\n\n{body}\n",
        )
    return docs


REVIEWED_PATH = Path("evals/pii_reviewed.txt")


def load_reviewed(path: Path = REVIEWED_PATH) -> set[tuple[str, str, str]]:
    """Owner-acknowledged soft findings, one per line: `path | rule | snippet substring`. `#` starts a comment."""
    if not path.is_file():
        return set()
    rows = (line.split("#", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines())
    parts = [tuple(p.strip() for p in row.split("|")) for row in rows if row]
    bad = [p for p in parts if len(p) != 3]
    if bad:
        raise ValueError(f"{path}: expected `path | rule | substring`, got {bad}")
    return set(parts)  # type: ignore[arg-type]


def is_reviewed(path: str, f: Finding, reviewed: set[tuple[str, str, str]]) -> bool:
    return any(p == path and r == f.rule and s.lower() in f.snippet.lower() for p, r, s in reviewed)


def ingest(site: Path, out: Path, reviewed: set[tuple[str, str, str]] | None = None) -> list[tuple[str, Finding]]:
    """Write knowledge docs to `out`. Raises (writing nothing) on blocking PII. Returns UNREVIEWED soft findings."""
    docs = build_docs(site)
    reviewed = reviewed or set()
    review: list[tuple[str, Finding]] = []
    for path, text in docs.items():
        for f in find_pii(text):
            if f.level == "block":
                raise ValueError(f"blocking PII ({f.rule}) in {path}: {f.snippet!r}. Nothing was written.")
            if not is_reviewed(path, f, reviewed):
                review.append((path, f))
    out.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=".ingest-", dir=out)
    )  # render fully first so a failure never leaves a half-empty KB
    try:
        for path, text in docs.items():
            dest = staging / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
        for name in GENERATED:  # only replace what we generate; never touch README.md or anything else
            target = out / name
            if target.is_symlink() or target.is_file():
                target.unlink()
            elif target.is_dir():
                shutil.rmtree(target)
            if (staging / name).exists():
                shutil.move(staging / name, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return review


def main() -> None:
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Extract the personal site's content into knowledge/ (read-only on the site)."
    )
    parser.add_argument("site_dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("knowledge"))
    parser.add_argument(
        "--strict", action="store_true", help="exit 1 if any soft PII finding is not in evals/pii_reviewed.txt"
    )
    args = parser.parse_args()
    review = ingest(args.site_dir, args.out, load_reviewed())
    print(f"wrote knowledge to {args.out}/")
    for path, f in review:
        print(f"  UNREVIEWED [{f.rule}] {path}: ...{f.snippet}...")
    print(f"{len(review)} unreviewed item(s): the agent may repeat anything written to knowledge/.")
    print(
        f"Acknowledge false positives in {REVIEWED_PATH} (`path | rule | substring`); edit the site to fix real ones."
    )
    if args.strict and review:
        sys.exit(1)
