"""Flatten the stationary control and robustness conditions of every development run.

Run inside the VOC image:
    docker compose -f compose.yaml -f compose.integration.yaml run --rm -T --entrypoint python \
        isac /workspace/evidence/integration-20261212/make_controls_table.py
Reads each <run>/summary.json and writes controls_table.csv next to this script.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

BASE = Path(__file__).parent
FIELDS = ["run", "condition", "arm", "worlds", "eligible", "timely", "failure", "false_alarms",
          "idle_s", "fa_per_idle_min", "fa_upper95_per_idle_min", "looks_attempted",
          "looks_abstained", "used_slot_fraction_mean"]
rows = []
for summary in sorted(BASE.glob("*/summary.json")):
    run = summary.parent.name
    if run == "pilot":
        continue
    ctl = json.loads(summary.read_text()).get("controls", {})
    st = ctl.get("stationary", {})
    for r in st.get("arms", []):
        rows.append({"run": run, "condition": "stationary_robot_active_sensing", **r})
    for cond, arms in sorted(ctl.get("robustness", {}).items()):
        for r in arms:
            rows.append({"run": run, "condition": cond, **r})
with (BASE / "controls_table.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
print(f"wrote controls_table.csv ({len(rows)} rows)")
for r in rows:
    if r["arm"] in ("A", "B", "C", "D"):
        print(r["run"], r["condition"], r["arm"], "elig", r.get("eligible"), "timely", r.get("timely"),
              "fa", r.get("false_alarms"), "ub95", round(r.get("fa_upper95_per_idle_min") or 0, 3))
