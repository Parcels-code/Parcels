"""Ensure notebooks enable MyST-NB temporary execution directories."""

import json
import sys
from pathlib import Path


def check_notebook(path: Path) -> bool:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    metadata = notebook.setdefault("metadata", {})
    mystnb = metadata.get("mystnb")

    if not isinstance(mystnb, dict):
        mystnb = {}
        metadata["mystnb"] = mystnb

    if mystnb.get("execution_in_temp") is True:
        return False

    mystnb["execution_in_temp"] = True
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return True


if __name__ == "__main__":
    modified = False
    for filename in sys.argv[1:]:
        if check_notebook(Path(filename)):
            print(f"{filename}: added mystnb.execution_in_temp = true")
            modified = True

    if modified:
        sys.exit(1)
