from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "deliverables" / "study-0ba4f0ea665f4eb300d1"


def test_paired_table_marginals_and_contingency():
    if not (PKG / "data" / "primary_event_table" / "event_paired.csv").exists():
        pytest.skip("packaged event table is not present in this runtime")
    event = pd.read_csv(PKG / "data" / "primary_event_table" / "event_paired.csv")
    cont = pd.read_csv(PKG / "data" / "primary_event_table" / "paired_contingency.csv").iloc[0]
    assert len(event) == 24
    assert event.seed.nunique() == 23
    assert int(event.timely_fused.sum()) == 6
    assert int(event.timely_nocomms.sum()) == 4
    both = int((event.timely_fused & event.timely_nocomms).sum())
    fused_only = int((event.timely_fused & ~event.timely_nocomms).sum())
    nocomms_only = int((~event.timely_fused & event.timely_nocomms).sum())
    neither = int((~event.timely_fused & ~event.timely_nocomms).sum())
    assert (both, fused_only, nocomms_only, neither) == (4, 2, 0, 18)
    assert both + fused_only + nocomms_only + neither == 24
    assert both + fused_only == 6
    assert both + nocomms_only == 4
    assert int(cont.both_timely) == both
    assert int(cont.fused_only) == fused_only
    assert int(cont.nocomms_only) == nocomms_only
    assert int(cont.neither) == neither
    assert int(cont.fused_timely) == 6
    assert int(cont.nocomms_timely) == 4
