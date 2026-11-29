
import json
from collections import Counter
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "dataset" / "raw"

files = sorted(RAW_DIR.glob("*.json"))

print(f"Found {len(files):,} files")
print("Starting analysis...")

# ============================================================
# PART 1: REWARD DISTRIBUTION
# ============================================================

wins = Counter()

for i, f in enumerate(files, start=1):
    try:
        with open(f, encoding="utf-8") as file:
            data = json.load(file)

        rewards = tuple(data.get("rewards", []))
        wins[rewards] += 1

    except (json.JSONDecodeError, OSError, KeyError) as err:
        print(f"Error reading {f.name}: {err}")

    if i % 1000 == 0:
        print(f"Processed {i:,} files")

print("\n" + "=" * 60)
print("REWARD DISTRIBUTION")
print("=" * 60)

print(wins)

# ============================================================
# PART 2: INSPECT FIRST JSON FILE
# ============================================================

if not files:
    raise SystemExit("No JSON files found.")

with open(files[0], encoding="utf-8") as file:
    d = json.load(file)

print("\n" + "=" * 60)
print("JSON STRUCTURE INSPECTION")
print("=" * 60)

print("\nFile:", files[0].name)
print("Top-level keys:", list(d.keys()))

steps = d.get("steps", [])

print("Total steps:", len(steps))

if steps:
    print("\nFIRST STEP TYPE:")
    print(type(steps[0]))

    print("\nFIRST STEP CONTENT:")
    print(json.dumps(steps[0], indent=2)[:5000])

# ============================================================
# PART 3: PLAYER LOG DISCOVERY
# ============================================================

counts = [Counter(), Counter()]
example = {}

files_with_logs = [0, 0]
total_logs = [0, 0]

print("\n" + "=" * 60)
print("PLAYER LOG DISCOVERY")
print("=" * 60)

for file_index, f in enumerate(files, start=1):

    try:
        with open(f, encoding="utf-8") as file:
            data = json.load(file)

        steps = data.get("steps", [])

        file_found_logs = [False, False]

        # Reset previous logs for each battle
        prev = [None, None]

        for step_index, step in enumerate(steps):

            if not isinstance(step, (list, tuple)):
                continue

            for p, e in enumerate(step[:2]):

                if not isinstance(e, dict):
                    continue

                observations = e.get("observations") or {}

                if not isinstance(observations, dict):
                    continue

                logs = observations.get("logs") or []

                if not isinstance(logs, list):
                    continue

                # Skip empty or repeated log snapshots
                key = json.dumps(logs, sort_keys=True)

                if not logs or key == prev[p]:
                    continue

                prev[p] = key

                file_found_logs[p] = True

                for ev in logs:

                    if not isinstance(ev, dict):
                        continue

                    event_type = ev.get("type", "UNKNOWN")

                    counts[p][event_type] += 1
                    total_logs[p] += 1

                    example.setdefault(event_type, ev)

        for p in range(2):
            if file_found_logs[p]:
                files_with_logs[p] += 1

    except (json.JSONDecodeError, OSError, TypeError) as err:
        print(f"Error processing {f.name}: {err}")

    if file_index % 1000 == 0:
        print(f"Log analysis: {file_index:,}/{len(files):,}")

# ============================================================
# PART 4: RESULTS
# ============================================================

print("\n" + "=" * 60)
print("PLAYER STREAM RESULTS")
print("=" * 60)

print("\nP1 stream:")
print(sorted(counts[0].items()))

print("\nP2 stream:")
print(sorted(counts[1].items()))

print("\nFiles containing logs:")
print("P1:", files_with_logs[0])
print("P2:", files_with_logs[1])

print("\nTotal extracted log events:")
print("P1:", total_logs[0])
print("P2:", total_logs[1])

# ============================================================
# PART 5: EXAMPLE EVENTS
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE EVENTS")
print("=" * 60)

for event_type, ev in sorted(example.items()):
    print(f"\n{event_type}:")
    print(json.dumps(ev, indent=2))

# ============================================================
# PART 6: SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)

print("Total battle files:", len(files))
print("Reward categories:", len(wins))
print("Unique P1 event types:", len(counts[0]))
print("Unique P2 event types:", len(counts[1]))

print("\nAnalysis complete.")
