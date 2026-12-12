"""Feasible-schedule table: what the token bucket grants for the families in the study.

Run inside the VOC image (not on the host):

    docker compose -f compose.yaml -f compose.integration.yaml run --rm -T --entrypoint python \
        isac /workspace/evidence/integration-20261212/make_feasible_schedule_table.py

Uses isaclab.feasibility, the module the scheduler-side placement calls, and replays admission
with the same refill, capacity clip and spend as CommonScheduler.admit. Slot = 0.5 ms.
Starting bucket states: full (capacity 1.5), one token, and empty.
"""

from __future__ import annotations

import csv
from pathlib import Path

from isaclab.feasibility import TokenView, place, replay, unconstrained_endpoint

SLOT_MS = 0.5
APERTURE = 132
CAPACITY = 1.5
OUT = Path(__file__).with_name("feasible_schedule_table.csv")

rows = []
for budget in (0.05, 0.025):
    for tokens in (CAPACITY, 1.0, 0.0):
        view = TokenView(tokens=tokens, capacity=CAPACITY, refill_per_slot=budget, last_slot=0)
        for kind in ("uniform", "endpoint"):
            for n in (6, 8):
                for allow_fewer in (False, True):
                    p = place(kind, 0, APERTURE, n, view, 0, allow_fewer=allow_fewer)
                    slots = list(p.slots)
                    gaps = [b - a for a, b in zip(slots, slots[1:])]
                    rows.append({
                        "budget_tokens_per_slot": budget, "start_tokens": tokens, "family": kind,
                        "requested_samples": n, "allow_fewer": allow_fewer,
                        "granted_samples": len(slots), "feasible": p.feasible, "reason": p.reason,
                        "min_gap_slots": min(gaps) if gaps else "", "slots": " ".join(map(str, slots)),
                        "span_ms": (slots[-1] - slots[0]) * SLOT_MS if slots else ""})
    # The audit's unconstrained 0.5 ms cluster, replayed through the same bucket.
    view = TokenView(tokens=CAPACITY, capacity=CAPACITY, refill_per_slot=budget, last_slot=0)
    cluster = unconstrained_endpoint(0, 8, APERTURE)
    ok, why, _ = replay(cluster, view, 0)
    rows.append({"budget_tokens_per_slot": budget, "start_tokens": CAPACITY,
                 "family": "unconstrained_endpoint_cluster", "requested_samples": 8,
                 "allow_fewer": False, "granted_samples": 8 if ok else 0, "feasible": ok,
                 "reason": why, "min_gap_slots": 1, "slots": " ".join(map(str, cluster)),
                 "span_ms": APERTURE * SLOT_MS})

with OUT.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"wrote {OUT} ({len(rows)} rows)")
for r in rows:
    print({k: r[k] for k in ("budget_tokens_per_slot", "start_tokens", "family",
                              "requested_samples", "allow_fewer", "granted_samples", "reason")})
