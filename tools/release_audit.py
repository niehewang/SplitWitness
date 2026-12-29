"""Check the current source snapshot and detect accidental sensitive files."""
from pathlib import Path
import io
import re
import tokenize

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = set(""".gitattributes
.gitignore
CITATION.cff
README.md
SECURITY.md
reproducibility/README.md
reproducibility/assets.py
reproducibility/config.py
reproducibility/requirements.txt
reproducibility/run.py
reproducibility/test_cli.py
src/angles.py
src/detector.py
src/envelope.py
src/extract.py
src/forensics.py
src/learn.py
src/mark.py
src/metrics.py
src/mixture_utility.py
src/nullcheck.py
src/power.py
src/projections.py
src/refine.py
src/rivals.py
src/signedls.py
src/stress.py
src/textdata.py
src/witness.py
tools/check.py
tools/release_audit.py""".splitlines())
PUBLIC_DOMAINS = {
    "amazon-massive-nlu-dataset.s3.amazonaws.com", "doi.org", "download.pytorch.org",
    "github.com", "huggingface.co", "papers.nips.cc", "pytorch.org",
    "raw.githubusercontent.com", "www.modelscope.cn"
}
PATTERNS = {
    "credentials": r"(?i)-----BEGIN [ A-Z0-9]*PRIVATE KEY|(?:gh[pousr]_|github_pat_|hf_|sk-)[a-z0-9_-]{18,}|"
                   r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|(?:password|passwd|api[_-]?key|authorization|cookie|"
                   r"session[_-]?id|client[_-]?secret|access[_-]?token|refresh[_-]?token)\s*[:=]\s*[^\s]{5,}|"
                   r"(?:[?&](?:signature|token|auth|X-Amz-Signature)=)|\bbearer\s+\S{12,}",
    "local path": r"(?i)(?:\b[a-z]:[\\/](?!/)|(?<![\w.])/(?:home|Users|mnt|data|private|tmp|root)/[\w.-]+/|"
                  r"\\\\[a-z0-9_.-]+\\(?:Users|share|homes)\\|~[/\\](?:\.ssh|\.aws))",
    "infrastructure": r"(?i)\b(?:tailscale|proxyjump|ssh-rsa|ssh-ed25519|ssh\s+[-a-z])\b|"
                      r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])|"
                      r"\b[\w.-]+\.(?:internal|lan|local)\b|(?:drive|docs)\.google\.com/",
    "private notes": r"(?i)\b(?:research[ _-](?:os)|hand(?:off)|current_(?:decision)|next_(?:action)|project_(?:state)|"
                     r"idea_(?:decision)|experiment_(?:execution)|paper_(?:writing)|chat(?:gpt)|co(?:dex)|open(?:ai)|reviewer[- ]response|"
                     r"submitted to|target journal|under review|manuscript for|T(?:PAMI|IFS|DSC|SC|MM|NNLS))\b|"
                     r"\.research[-/]|(?:^|\s)research/[\w/]+\.md",
    "unnecessary contact": r"(?i)[\w.+-]+@[\w.-]+\.[a-z]{2,}",
}
DANGEROUS = {".key", ".pem", ".pfx", ".p12", ".ckpt", ".safetensors", ".pt", ".bin", ".parquet", ".jsonl"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inspect_text(path, text):
    # Ignore matrix multiplication when checking for addresses in Python.
    strings = text
    if path.endswith(".py"):
        compile(text, path, "exec")
        strings = "\n".join(t.string for t in tokenize.generate_tokens(io.StringIO(text).readline)
                            if t.type in (tokenize.STRING, tokenize.COMMENT))
    for label, pattern in PATTERNS.items():
        require(not re.search(pattern, strings if label == "unnecessary contact" else text),
                path + " contains a potential " + label)
    for authority in re.findall(r"https?://([^/\s\"']+)", text):
        require(authority.lower() in PUBLIC_DOMAINS, path + " contains an unlisted network location")


def audit():
    seen = set()
    for path in ROOT.rglob("*"):
        rel = path.relative_to(ROOT)
        if ".git" in rel.parts:
            continue
        require(not path.is_symlink(), "Unexpected link")
        if path.is_dir() or ("__pycache__" in rel.parts and path.suffix == ".pyc"):
            continue
        name = rel.as_posix()
        require(name in EXPECTED, "Use a clean source tree. Unexpected path " + name)
        require(path.stat().st_size < 250_000 and
                (path.suffix in {".py", ".md", ".cff"} or path.name in {".gitignore", ".gitattributes", "requirements.txt"}),
                "Unexpected type or size " + name)
        text = path.read_text(encoding="utf-8")
        if name == "tools/release_audit.py":
            compile(text, name, "exec")
        else:
            inspect_text(name, text)
        seen.add(name)
    require(seen == EXPECTED, "Missing files " + repr(sorted(EXPECTED - seen)))
    guide = (ROOT / "README.md").read_text(encoding="utf-8")
    require("CITATION.cff" in guide and "SECURITY.md" in guide and "No software license" in guide,
            "Review software terms and credits")
    print("Current source layout checked for", len(seen), "files")


if __name__ == "__main__":
    audit()
