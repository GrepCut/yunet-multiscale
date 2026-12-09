"""Build the Hugging Face model card: huggingface/metadata.yml as frontmatter + README.md.

GitHub shows YAML frontmatter as a table at the top of the README and ignores it
for search, so the metadata lives in its own file and is joined only for the Hub.

    python scripts/make_hf_readme.py            # writes build/hf/README.md
    python scripts/make_hf_readme.py -o out.md
"""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", type=Path, default=ROOT / "build" / "hf" / "README.md")
    args = parser.parse_args()

    metadata = (ROOT / "huggingface" / "metadata.yml").read_text(encoding="utf-8").strip()
    body = (ROOT / "README.md").read_text(encoding="utf-8")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(f"---\n{metadata}\n---\n\n{body}", encoding="utf-8", newline="\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
