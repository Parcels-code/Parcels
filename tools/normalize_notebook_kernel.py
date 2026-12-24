"""Normalize notebook kernel display names without changing kernel selection."""

import json
import sys
from pathlib import Path


def normalize_notebook(path: Path) -> None:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    kernelspec = notebook.get("metadata", {}).get("kernelspec")
    if kernelspec is None:
        return

    name = kernelspec["name"]
    display_name = "Python 3" if name == "python3" else name

    canonical_kernelspec = {
        "language": kernelspec["language"],
        "name": name,
        "display_name": display_name,
    }
    if list(kernelspec) != list(canonical_kernelspec):
        notebook["metadata"]["kernelspec"] = canonical_kernelspec
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        normalize_notebook(Path(filename))
