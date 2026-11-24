import json 
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
d = json.load(open(next((ROOT / "dataset" / "raw").glob("*.json")), encoding="utf-8"))
print("rewards: ", d["rewards"], "statuses", d["statuses"])

for i in (60,61,62):
    for p, e in enumerate(d["steps"][i]):
        print(i, p, "action:", str(e["action"])[:200])
        print("     logs:", str((e["observation"] or {}).get("logs"))[:400])