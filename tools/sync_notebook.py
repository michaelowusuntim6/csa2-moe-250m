"""Regenerate the notebook's %%writefile cells from src/*.py (keeps git-tracked sources authoritative)."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(ROOT, "ced_csa2_moe_300m_a15m_V3.ipynb")
SRC = os.path.join(ROOT, "src")

nb = json.load(open(NB))
seen = set()
for cell in nb["cells"]:
    src = "".join(cell["source"])
    if not src.startswith("%%writefile "):
        continue
    fn = src.split("\n")[0].split()[1]
    seen.add(fn)
    path = os.path.join(SRC, fn)
    with open(path) as f:
        body = f.read()
    cell["source"] = (f"%%writefile {fn}\n" + body).splitlines(keepends=True)

missing = set(os.listdir(SRC)) - seen - {"__pycache__"}
if missing:
    raise SystemExit(f"src files with no notebook cell: {missing}")

json.dump(nb, open(NB, "w"), indent=1, ensure_ascii=False)
print("synced", len(seen), "writefile cells")
