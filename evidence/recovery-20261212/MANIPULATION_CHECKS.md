# Manipulation Checks (Section 4)

Development seed 2001. `manipulation_checks.csv` records the consumer-side
changes for each intervention. A changed outcome is not guaranteed; the check is
whether the intended input actually changed.

| ID | Scenario | Implemented intervention | Consumer-side evidence | Status |
|---|---|---|---|---|
| S01 | Network delay | `traffic.delay_ms` 10→200 ms | forecast changed, requests changed | PASS |
| S02 | Network load | `load_multiplier` 1.0→0.95; packet count/occupancy changed | packets and decisions changed | PASS |
| S03 | Misassociation | donor-world packet stream routed to target device key | packets/forecast/decisions changed | PASS |
| S04 | False commands | false command records plus observable packets without motion | packets/forecast/outcomes changed | PASS |
| S05 | Shuffled cues | timestamp-ready histories shuffled; contract preserved | forecast/requests changed | PASS |
| S06 | Loss | independent and correlated burst-loss scenarios | packet counts/detector changed in both; run through production stress runner | PASS |
| S07 | Silent motion/new devices | packet suppression and new-device traffic | packets/forecast/decisions changed | PASS |
| S08 | SNR | `radio.snr_db` branch; density refit condition repaired | detector/outcomes changed | PASS; frozen vs retrained protocols still need separate reporting |
| S09 | Sham traffic trigger | frequency/burst-preserving time rotation, onset disrupted | forecast/decisions changed; production stress rows present | PASS |

The S08 historical condition checked `radio__snr_db` in the metadata while the
sweep supplied `x_snr_db`; the density refit therefore did not run. The condition
now accepts `x_snr_db`. This is a confirmed implementation bug, corrected before
any new confirmatory use.

S06 and S09 are now implemented and exercised through the production stress runner. The sham control is not better than the sensing-only arm in development.

Source: `manipulation_checks.csv`, `manipulation_checks.log`;
implementation in `src/isaclab/studies.py`.
