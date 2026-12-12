import pandas as pd
import pytest

from isaclab.schemas import ensure_frame


def test_bad_schema_rejected():
    with pytest.raises(ValueError):
        ensure_frame("decisions", pd.DataFrame({"policy": ["p"]}))


def test_unknown_table():
    with pytest.raises(ValueError):
        ensure_frame("nope", pd.DataFrame())
