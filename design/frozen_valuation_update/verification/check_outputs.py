"""Verify the two public CSV files against the hashes from PR #77."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def verify(repo_dir):
    manifest = json.loads((HERE / "run_manifest.json").read_text(encoding="utf-8"))
    for filename, entry in manifest["outputs"].items():
        content = (repo_dir / filename).read_bytes().replace(b"\r\n", b"\n")
        digest = hashlib.sha256(content).hexdigest()
        if digest != entry["committed_blob_content_sha256_lf"]:
            raise ValueError(f"SHA-256 mismatch for {filename}: {digest}")
        print(f"{digest}  {filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", type=Path, default=HERE.parents[2])
    verify(parser.parse_args().repo_dir)
