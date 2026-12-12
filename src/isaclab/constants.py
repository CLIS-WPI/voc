"""Physical and protocol constants.  All times are signed int64 nanoseconds."""

from __future__ import annotations

NS_PER_S = 1_000_000_000
NS_PER_MS = 1_000_000

SPEED_OF_LIGHT = 299_792_458.0  # m/s

EVIDENCE_CLASSES = (
    "SYNTHETIC",
    "RAY_TRACED",
    "TRAFFIC_ONLY",
    "OTA_REPLAY",
    "HYBRID",
    "PAIRED_REAL",
)

MANDATORY_TABLE_FIELDS = (
    "schema_version",
    "source_id",
    "session_id",
    "episode_id",
    "evidence_class",
    "row_id",
)
