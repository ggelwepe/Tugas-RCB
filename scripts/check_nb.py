"""Periksa hasil eksekusi notebook: error, dan simpan semua output teks ke nb_out.txt."""
import io
import json
import sys

NB = sys.argv[1] if len(sys.argv) > 1 else "Tugas_1_BUSI_Pattern_Recognition.ipynb"
OUT = sys.argv[2] if len(sys.argv) > 2 else "nb_out.txt"
nb = json.load(open(NB, encoding="utf-8"))
buf = io.StringIO()
err = 0
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    parts = []
    for o in c.get("outputs", []):
        if o.get("output_type") == "error":
            err += 1
            parts.append("!! ERROR %s: %s" % (o["ename"], o["evalue"]))
            parts.extend(o.get("traceback", [])[-4:])
        elif o.get("output_type") == "stream":
            parts.append("".join(o["text"]).rstrip())
        elif o.get("output_type") in ("execute_result", "display_data"):
            data = o.get("data", {})
            if "image/png" in data:
                parts.append("[gambar]")
            elif "text/plain" in data:
                parts.append("".join(data["text/plain"]).rstrip())
    if parts:
        buf.write("=" * 70 + "\nSEL %d (exec %s)\n%s\n"
                  % (i, c.get("execution_count"), "\n".join(parts)))

n_exec = sum(1 for c in nb["cells"] if c["cell_type"] == "code" and c.get("execution_count"))
n_img = sum(1 for c in nb["cells"] if c["cell_type"] == "code"
            for o in c.get("outputs", []) if "image/png" in o.get("data", {}))
buf.write("\nRINGKASAN: sel=%d, code ter-eksekusi=%d, gambar=%d, error=%d\n"
          % (len(nb["cells"]), n_exec, n_img, err))

with open(OUT, "w", encoding="utf-8") as f:
    f.write(buf.getvalue())
print("error cells:", err, "| gambar:", n_img, "| code executed:", n_exec)
