"""Smoke test: jalankan src/tugas1.py dengan CV & grid diperkecil, tanpa plot interaktif."""
import os
import re
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
src = open("src/tugas1.py", encoding="utf-8").read()

subs = [
    (r"N_OUTER, N_INNER = 5, 3", "N_OUTER, N_INNER = 2, 2"),
    (r'"clf__C": \[0\.1, 0\.5, 1, 5, 20\]', '"clf__C": [1]'),
    (r'"clf__gamma": \["scale", 0\.01, 0\.05, 0\.2\]', '"clf__gamma": ["scale"]'),
    (r'"select__k": \[5, 10, 15, 21\]', '"select__k": [5, 21]'),
    (r'"clf__max_depth": \[3, 6, None\]', '"clf__max_depth": [None]'),
    (r'"clf__min_samples_leaf": \[1, 3, 8\]', '"clf__min_samples_leaf": [1]'),
    (r"\[4, 8, 12, 15\]", "[4, 15]"),
    (r"\[3, 5, 6\]", "[3, 6]"),
    (r"n_estimators=300", "n_estimators=50"),
]
for a, b in subs:
    new = re.sub(a, b, src)
    assert new != src, "pola tidak ketemu: " + a
    src = new

path = os.path.join(os.environ.get("TEMP", "/tmp"), "smoke_tugas1.py")
with open(path, "w", encoding="utf-8") as f:
    f.write(src)

g = {"__name__": "__main__", "__file__": path}
exec(compile(src, path, "exec"), g)
print("\nSMOKE TEST OK")
