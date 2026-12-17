"""Rebuild SOURCE_MANIFEST_SHA256.json (SHA-256 of protocol, source code and datasets).

final_runner.py refuses to run when a listed file does not match its digest.
Run this only after an intentional change to code or data:
    python scripts/build_manifest.py
"""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = ["FINAL_PROTOCOL.json", "requirements.txt", "*.py", "arraybench/*.py",
            "methods/*.py", "dataset/*"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    files = sorted({p for pat in PATTERNS for p in ROOT.glob(pat)
                    if p.is_file() and p.suffix != ".md"})
    protocol = json.loads((ROOT / "FINAL_PROTOCOL.json").read_text(encoding="utf-8"))
    manifest = {
        "package_build_id": protocol["protocol_id"],
        "protocol_sha256": sha256(ROOT / "FINAL_PROTOCOL.json"),
        "files": {p.relative_to(ROOT).as_posix(): sha256(p) for p in files},
    }
    (ROOT / "SOURCE_MANIFEST_SHA256.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{len(files)} files written to SOURCE_MANIFEST_SHA256.json")


if __name__ == "__main__":
    main()
