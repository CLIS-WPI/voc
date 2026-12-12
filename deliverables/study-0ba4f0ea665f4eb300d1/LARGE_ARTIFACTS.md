# Large artifacts

The package contains every per-run manifest, metric, status and checksum, but
not the 95 MB of decision, outcome, ledger and IQ-like parquet records.

Full frozen study directory:

`/home/tanglab/Desktop/TheVOC/artifacts/study-0ba4f0ea665f4eb300d1`

Each run directory contains `decisions.parquet`, `outcomes.parquet`,
`resource_ledger.parquet`, `quality.json`, `SHA256SUMS` and `SHA256SUMS`-covered
files. The package's `data/run_file_checksums.csv` records the file hashes so a
copy of the full directory can be checked without trusting the copy.

To verify a full copy from a clean checkout:

```bash
docker compose run --rm -T isac verify --study-id study-0ba4f0ea665f4eb300d1
```
