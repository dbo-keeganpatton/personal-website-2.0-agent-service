"""The repo is PUBLIC. Fail loudly if a tracked file looks like it contains a credential or the owner's private email."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent.parent
PATTERNS = {
    "anthropic key": re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}"),
    "openai-style key": re.compile(r"\bsk-[A-Za-z0-9]{32,}"),
    "github token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    "huggingface token": re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    "private key block": re.compile(r"BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY"),
    "filled-in api key": re.compile(r"API_KEY\s*=\s*[A-Za-z0-9_-]{20,}"),
    "owner's private email": re.compile(r"keeganpatton@gmail\.com"),
}


def test_tracked_files_contain_no_secrets() -> None:
    files = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split("\0")
    problems = []
    for name in filter(None, files):
        if name == "tests/test_no_secrets.py" or not (ROOT / name).is_file():
            continue
        text = (ROOT / name).read_text(encoding="utf-8", errors="ignore")
        problems += [f"{name}: {label}" for label, pat in PATTERNS.items() if pat.search(text)]
    assert not problems, problems


def test_env_file_is_gitignored() -> None:
    result = subprocess.run(["git", "check-ignore", ".env"], cwd=ROOT, capture_output=True)
    assert result.returncode == 0
