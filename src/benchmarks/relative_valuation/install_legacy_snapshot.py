"""Install selected verified snapshot files without replacing existing outputs."""

import argparse
import hashlib
import shutil
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def install(snapshot, destination, names):
    """Copy missing files; fail before writing if any existing file differs."""
    snapshot, destination = Path(snapshot), Path(destination)
    paths = [(snapshot / name, destination / name) for name in names]
    for source, target in paths:
        if not source.is_file():
            raise FileNotFoundError(source)
        if target.exists() and (
            not target.is_file() or digest(source) != digest(target)
        ):
            raise FileExistsError(f"Refusing to replace a different output: {target}")
    destination.mkdir(parents=True, exist_ok=True)
    for source, target in paths:
        if not target.exists():
            # Exclusive creation protects a file that appears during the copy.
            with source.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    if any(Path(name).name != name for name in args.names):
        parser.error("Names must be simple filenames")
    install(args.snapshot, args.destination, args.names)


if __name__ == "__main__":
    main()
