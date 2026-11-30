#!/usr/bin/env python3
"""Bangun main.ipynb dari Lampiran B pada PRD.md.
Pemakaian: python build_notebook.py PRD.md main.ipynb"""
import json
import re
import sys
from pathlib import Path

FENCE = "`" * 4
args = sys.argv[1:]
force = "--force" in args
args = [arg for arg in args if arg != "--force"]
src_path = args[0] if len(args) > 0 else "PRD.md"
out_path = args[1] if len(args) > 1 else "main.ipynb"

if Path(out_path).exists() and not force:
    raise SystemExit(
        f"Tujuan sudah ada: {out_path}. Jangan menimpa notebook aktif; "
        "gunakan --force hanya bila memang ingin membangunnya ulang."
    )

text = open(src_path, encoding="utf-8").read()
start = text.index("\n## Lampiran B. Kode Lengkap")
end = text.find("\n## Lampiran C.", start)
section = text[start:end if end != -1 else len(text)]

pattern = re.compile(
    r"<!-- CELL type=(markdown|code) id=(\S+) -->\n" + FENCE + r"[a-z]*\n(.*?)\n" + FENCE,
    re.S,
)
cells = []
for cell_type, cell_id, body in pattern.findall(section):
    cell = {"cell_type": cell_type, "metadata": {}, "id": cell_id,
            "source": body.splitlines(keepends=True)}
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    cells.append(cell)

ids = [c["id"] for c in cells]
assert cells, "Tidak ada sel ditemukan pada Lampiran B"
assert len(ids) == len(set(ids)), "ID sel ganda"
assert len(cells) == 53, f"Jumlah sel tidak sesuai Lampiran B (diharapkan 53, ditemukan {len(cells)})"

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
tmp_path = Path(out_path).with_suffix(Path(out_path).suffix + ".tmp")
with open(tmp_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=1)
tmp_path.replace(out_path)
print(f"{len(cells)} sel ditulis ke {out_path}")
