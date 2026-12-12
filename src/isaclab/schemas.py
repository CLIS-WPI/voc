"""Table schemas, validation and Parquet I/O with mandatory provenance fields."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import pandas as pd

from .constants import MANDATORY_TABLE_FIELDS

SCHEMA_VERSION = "1.0.0"

TABLES: dict[str, list[str]] = {
    "traffic": ["device_key", "direction", "length_bytes", "protocol", "observed_ns",
                "available_ns", "capture_point"],
    "commands": ["issue_ns", "arrival_ns", "available_ns", "command_type", "units",
                 "permission_scope"],
    "truth": ["target_key", "position_m", "velocity_mps", "onset_ns", "end_ns",
              "uncertainty_ns", "annotation_method", "valid_interval"],
    "radio": ["link_key", "tx_key", "rx_key", "acquisition_ns", "available_ns",
              "srs_configuration", "antenna_geometry", "sample_mask", "array_uri"],
    "decisions": ["policy", "decision_ns", "input_cutoff_ns", "prior", "statistic",
                  "action", "requested_cost", "granted_cost", "denial_reason",
                  "deadline_ns"],
    "outcomes": ["event_key", "alarm_ns", "matched", "missed", "late", "latency_ms",
                 "exposure_s", "false_alarms", "cost", "cost_unit"],
    "resource_ledger": ["request_ns", "apply_ns", "cost", "cost_unit", "granted",
                        "shared", "denial_reason", "budget_tokens",
                        "budget_tokens_before", "budget_tokens_after"],
    "split": ["group_id", "session_id", "split", "asset_hash", "window_id",
              "ancestry_hash"],
}


def required_columns(table: str) -> list[str]:
    if table not in TABLES:
        raise KeyError(f"unknown table {table}")
    return list(MANDATORY_TABLE_FIELDS) + [c for c in TABLES[table]
                                           if c not in MANDATORY_TABLE_FIELDS]


def ensure_frame(table: str, rows: Iterable[Mapping[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    df = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    missing = [c for c in MANDATORY_TABLE_FIELDS if c not in df.columns]
    if missing:
        raise ValueError(f"{table}: missing mandatory columns {missing}")
    extra = [c for c in df.columns if c not in required_columns(table)]
    if extra:
        # Extra columns are permitted only when explicitly namespaced.
        bad = [c for c in extra if not c.startswith("x_")]
        if bad:
            raise ValueError(f"{table}: unexpected columns {bad}")
    if df["evidence_class"].isna().any():
        raise ValueError(f"{table}: null evidence_class")
    if df["row_id"].duplicated().any():
        raise ValueError(f"{table}: duplicate row_id")
    return df


def write_parquet(table: str, df: pd.DataFrame, path: str) -> None:
    from pathlib import Path
    from .provenance import atomic_write_bytes
    import pyarrow as pa
    import pyarrow.parquet as pq

    df = ensure_frame(table, df)
    table_pa = pa.Table.from_pandas(df, preserve_index=False)
    import io
    buf = io.BytesIO()
    pq.write_table(table_pa, buf, compression="zstd")
    atomic_write_bytes(Path(path), buf.getvalue())


def read_parquet(table: str, path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    return ensure_frame(table, df)


def write_table_any(tables: Mapping[str, pd.DataFrame], directory: str,
                    names: Iterable[str] | None = None) -> list[str]:
    from pathlib import Path
    out = []
    for name, df in tables.items():
        if names and name not in names:
            continue
        p = Path(directory) / f"{name}.parquet"
        write_parquet(name, df, str(p))
        out.append(str(p))
    return out
