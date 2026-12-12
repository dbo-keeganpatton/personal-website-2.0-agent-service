"""Ingest: turn the personal site's source (TSX components + markdown posts) into `knowledge/` markdown.

Reads the site repo READ-ONLY. Parsers are deliberately strict: if the site's code changes shape, ingest raises
instead of silently producing empty knowledge. Output is scanned for PII before anything is written.

Output layout (all generated, safe to delete and regenerate):
    knowledge/about.md  contact.md  experience/<job>.md  projects/<project>.md  posts/<post>.md
"""

import html
import re
import shutil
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
        quote = self.s[self.i]
        self.i += 1
        out: list[str] = []
        while self.i < len(self.s):
            c = self.s[self.i]
            if c == "\\":
                nxt = self.s[self.i + 1]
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
                if self.peek() == ",":
                    self.i += 1
            self.i += 1
            return items
        if c == "{":
            return self.obj()
        m = re.compile(r"-?\d+(?:\.\d+)?|null|true|false").match(self.s, self.i)
        if not m:
            raise ValueError(f"unsupported JS syntax at offset {self.i}: {self.s[self.i : self.i + 30]!r}")
        self.i = m.end()
        literals: dict[str, object] = {"null": None, "true": True, "false": False}
        return literals[m.group()] if m.group() in literals else float(m.group())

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
            if self.peek() == ",":
                self.i += 1
        self.i += 1
        return out


def parse_js_array(src: str, var: str) -> list[dict[str, object]]:
    """Find `const <var> ... = [ {...}, ... ]` and return the objects."""
    m = re.search(rf"const\s+{re.escape(var)}\b[^=]*=\s*\[", src)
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
    body = re.sub(r"<a\b.*?</a>", "", body, flags=re.S)  # buttons/links ("View on GitHub"): not content
    body = re.sub(r'<img\b[^>]*?alt="([^"]*)"[^>]*/>', "\x00(Image: \\1)\x00", body, flags=re.S)
    title_m = re.search(r"<h2\b[^>]*>(.*?)</h2>", body, flags=re.S)
    title = " ".join(html.unescape(title_m.group(1)).split()) if title_m else ""
    body = re.sub(r"<h2\b.*?</h2>", "", body, flags=re.S)
    body = re.sub(r"<h3\b[^>]*>(.*?)</h3>", "\x00## \\1\x00", body, flags=re.S)
    body = re.sub(r"<li\b[^>]*>(.*?)</li>", "\x00- \\1\x00", body, flags=re.S)
    body = re.sub(r"</?(?:p|div|ol|ul|hr|section)\b[^>]*>", "\x00", body)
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
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "phone": re.compile(r"(?<!\d)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)"),
    "street address": re.compile(
        r"\b\d{1,5}\s+(?:[A-Z][\w.]*\s+){1,3}(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Dr|Drive|Ln|Lane|Ct|Court|Way)\b"
    ),
}
_SOFT = {
    "income/salary": re.compile(r"\b(?:salary|income|wages?|paycheck|net worth|earn(?:s|ed|ing)?)\b", re.I),
    "family": re.compile(
        r"\b(?:wife|husband|spouse|girlfriend|boyfriend|fianc[ée]e?|married|son|daughter|kids?|children|"
        r"mother|father|mom|dad|parents?|brother|sister|family)\b",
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


def build_docs(site: Path) -> dict[str, str]:
    """Return {relative path: markdown} for the whole knowledge base."""
    docs: dict[str, str] = {}
    sidebar = (site / "components/Sidebar.tsx").read_text()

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

    for job in parse_js_array((site / "components/Jobs.tsx").read_text(), "jobs"):
        _require(job, "start", "company", "role", "description", "tech")
        end = job.get("end") or "Present"
        head = f"{job['role']} at {job['company']} ({job['start']} - {end})"
        tech = ", ".join(job["tech"])  # type: ignore[arg-type]
        docs[f"experience/{job['start']}-{slugify(str(job['company']))}-{slugify(str(job['role']))}.md"] = (
            f"# {head}\n\n{job['description']}\n\nTechnologies: {tech}\n"
        )

    projects = parse_js_array((site / "components/Projects.tsx").read_text(), "projects")
    for p in projects:
        _require(p, "id", "name", "category", "description", "tech")
        pid = int(p["id"])  # type: ignore[call-overload]
        modal_title, modal = jsx_to_markdown((site / f"components/Project{pid}.tsx").read_text())
        parts = [f"# {p['name']}", f"Category: {p['category']}"]
        if modal_title and modal_title != p["name"]:
            parts.append(f"Also called: {modal_title}")
        parts += [str(p["description"]), f"Technologies: {', '.join(p['tech'])}"]  # type: ignore[arg-type]
        if p.get("link"):
            parts.append(f"Link: {p['link']}")
        docs[f"projects/{slugify(str(p['name']))}.md"] = "\n\n".join(parts) + "\n\n" + modal + "\n"

    for post in sorted((site / "posts").glob("*.md")):
        meta, body = _fm(post.read_text())
        body = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"(Image: \1)", body)  # keep alt text, drop paths
        tags = ", ".join(meta.get("tags", []))  # type: ignore[arg-type]
        docs[f"posts/{post.stem}.md"] = (
            f"# {meta['title']}\n\nBlog post, published {meta['date']}. Tags: {tags}\n\n{body}\n"
        )
    return docs


def ingest(site: Path, out: Path) -> list[tuple[str, Finding]]:
    """Write knowledge docs to `out`. Raises (writing nothing) on blocking PII. Returns review findings."""
    docs = build_docs(site)
    review: list[tuple[str, Finding]] = []
    for path, text in docs.items():
        for f in find_pii(text):
            if f.level == "block":
                raise ValueError(f"blocking PII ({f.rule}) in {path}: {f.snippet!r}. Nothing was written.")
            review.append((path, f))
    out.mkdir(parents=True, exist_ok=True)
    for name in GENERATED:  # only remove what we generate; never touch README.md or anything else
        target = out / name
        shutil.rmtree(target) if target.is_dir() else target.unlink(missing_ok=True)
    for path, text in docs.items():
        dest = out / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text)
    return review


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract the personal site's content into knowledge/ (read-only on the site)."
    )
    parser.add_argument("site_dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("knowledge"))
    args = parser.parse_args()
    review = ingest(args.site_dir, args.out)
    print(f"wrote knowledge to {args.out}/")
    for path, f in review:
        print(f"  REVIEW [{f.rule}] {path}: ...{f.snippet}...")
    print(f"{len(review)} item(s) to review: the agent may repeat anything written to knowledge/.")
