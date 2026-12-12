# Result-to-source map

```
result_id            paper_item                                                                      tables                                            source_data                                               run_ids_file                                                           figure
       R1    Primary comparison                           tables/table_primary.csv;tables/table_primary.tex   data/policy_comparisons.csv;data/run_manifests.jsonl                              data/run_ids_primary_5pct.txt                             figures/paired_effect_by_session.pdf
       R2 Secondary comparisons                       tables/table_secondary.csv;tables/table_secondary.tex   data/policy_comparisons.csv;data/run_manifests.jsonl data/run_ids_secondary_2p5pct.txt;data/run_ids_s0_5pct.txt                                      figures/cost_vs_failure.pdf
       R3  World reconciliation tables/table_world_reconciliation.csv;tables/table_world_reconciliation.tex data/world_reconciliation.csv;data/run_manifests.jsonl                              data/run_ids_primary_5pct.txt                                                                 
       R4 Cost and false alarms       tables/table_cost_false_alarms.csv;tables/table_cost_false_alarms.tex        data/false_alarm_bounds.csv;data/run_record.csv                         data/run_ids_false_alarms_5pct.txt figures/false_alarms_vs_exposure.pdf;figures/cost_vs_failure.pdf
       R5      Oracle diagnosis                     tables/table_oracle_by_seed.csv;tables/table_oracle.tex data/oracle_diagnosis.json;data/oracle_trace_s5000.csv                               data/run_ids_oracle_5pct.txt                                                                 
```

Every run ID is listed in `data/run_record.csv` and `data/run_ids_*.txt`. Complete per-run manifests, metrics and status are in `data/run_manifests.jsonl`.
