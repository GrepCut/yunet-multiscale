"""Build the Hugging Face upload folder: the repo's git-tracked files plus a model card.

The model card is huggingface/metadata.yml as frontmatter + README.md. GitHub shows
YAML frontmatter as a table at the top of the README and ignores it for search, so
the metadata lives in its own file and is joined only for the Hub.

    python scripts/make_hf_readme.py            # fills build/hf/
    hf upload <user>/yunet-multiscale build/hf .
"""

import argparse
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Not shipped to the Hub: GitHub-only files and the card's own sources.
SKIP = {".gitignore", "README.md", "huggingface/metadata.yml"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", type=Path, default=ROOT / "build" / "hf")
    args = parser.parse_args()
    out: Path = args.output

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    tracked = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.split("\0")
    for rel in filter(None, tracked):
        if rel in SKIP:
            continue
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dest)

    metadata = (ROOT / "huggingface" / "metadata.yml").read_text(encoding="utf-8").strip()
    body = (ROOT / "README.md").read_text(encoding="utf-8")
    (out / "README.md").write_text(f"---\n{metadata}\n---\n\n{body}", encoding="utf-8", newline="\n")

    print(f"wrote {out}")


if __name__ == "__main__":
    main()
