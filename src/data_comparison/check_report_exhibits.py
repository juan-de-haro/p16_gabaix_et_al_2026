"""Check the extension's report inputs without triggering a data rebuild."""

import argparse
import re
from pathlib import Path


def check(section, output_dir):
    """Return missing or empty literal exhibit inputs referenced by the section."""
    text = Path(section).read_text(encoding="utf-8")
    names = set(re.findall(r"\\DC(?:Input|IncludeFigure)\{([^{}]+)\}", text))
    if not names:
        raise ValueError("No literal extension exhibit inputs found in section")
    return sorted(
        name
        for name in names
        if not (path := Path(output_dir) / name).is_file() or path.stat().st_size == 0
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    missing = check(args.section, args.output_dir)
    if missing:
        print("Missing or empty extension report inputs:")
        for name in missing:
            print(f"- {name}")
        raise SystemExit(1)
    print(
        "Extension exhibit files are present and nonempty; verify contents separately."
    )


if __name__ == "__main__":
    main()
