"""Publish the built ChartBook site in ``docs/`` to GitHub Pages.

The site is served from a separate public repository that holds only the
built site, never code or data pulls:

    https://github.com/juan-de-haro/p16_gabaix_et_al_2026-site
    https://juan-de-haro.github.io/p16_gabaix_et_al_2026-site/

Build the site first, then publish it:

    uv run doit build_chartbook_site
    uv run python src/publish_site.py

The script clones the site repository into a temporary folder, replaces its
contents with ``docs/`` (so pages removed from the site are removed online
too), commits, and pushes. Pushing needs write access to the site repository.
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from public_site_check import validate_public_site

SITE_REPO = "https://github.com/juan-de-haro/p16_gabaix_et_al_2026-site.git"
SITE_URL = "https://juan-de-haro.github.io/p16_gabaix_et_al_2026-site/"
BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "docs"
KEEP = {".git", "README.md"}


def git(*args, cwd):
    """Run a git command in ``cwd`` and return its standard output."""
    result = subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def source_commit():
    """Short hash of this repository's HEAD, with a mark if it has changes."""
    commit = git("rev-parse", "--short", "HEAD", cwd=BASE_DIR)
    if git("status", "--porcelain", cwd=BASE_DIR):
        commit += " plus uncommitted changes"
    return commit


def mirror(src, dest):
    """Replace everything in ``dest`` with the files of ``src``.

    ``.git`` and the site repository's own ``README.md`` are kept.
    """
    for item in dest.iterdir():
        if item.name in KEEP:
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()
    shutil.copytree(src, dest, dirs_exist_ok=True)


def main():
    if not (DOCS_DIR / "index.html").exists():
        sys.exit(
            "docs/index.html not found. Build the site first:\n"
            "    uv run doit build_chartbook_site"
        )

    try:
        validate_public_site(DOCS_DIR, BASE_DIR)
    except (ValueError, OSError, KeyError) as exc:
        sys.exit(f"Public site check failed before any push: {exc}")

    with tempfile.TemporaryDirectory() as tmp:
        site = Path(tmp) / "site"
        print(f"Cloning {SITE_REPO}")
        git("clone", "--depth", "1", SITE_REPO, str(site), cwd=tmp)

        mirror(DOCS_DIR, site)
        git("add", "--all", cwd=site)
        if not git("status", "--porcelain", cwd=site):
            print(f"The published site is already up to date: {SITE_URL}")
            return

        git(
            "commit",
            "-m",
            f"Publish ChartBook site (p16_gabaix_et_al_2026 {source_commit()})",
            cwd=site,
        )
        print("Pushing")
        git("push", cwd=site)

    print(f"Published. GitHub Pages updates in a minute or two: {SITE_URL}")


if __name__ == "__main__":
    main()
