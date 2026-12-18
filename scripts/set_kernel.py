"""Pasang kernelspec conda `rcb_tugas1` ke metadata notebook.

Pakai: python scripts/set_kernel.py [nama.ipynb]  (default: notebook Tugas 1)
"""
import json
import sys

NB = sys.argv[1] if len(sys.argv) > 1 else "Tugas_1_BUSI_Pattern_Recognition.ipynb"

with open(NB, encoding="utf-8") as f:
    nb = json.load(f)

nb["metadata"]["kernelspec"] = {
    "display_name": "Python (rcb_tugas1)",
    "language": "python",
    "name": "rcb_tugas1",
}
nb["metadata"].pop("jupytext", None)

with open(NB, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("kernelspec :", nb["metadata"]["kernelspec"])
print("jumlah sel :", len(nb["cells"]))
