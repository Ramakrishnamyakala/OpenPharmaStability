"""Tests for the opt-in strict CSV boundary."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from openpharmastability.contracts import Direction, ModelKind, Poolability
from openpharmastability.data import load_strict_csv, validate_strict_csv
from openpharmastability.data.io import load_csv
from openpharmastability.data.schema import STRICT_CSV_COLUMNS
from openpharmastability.data.schema import validate_and_select
from openpharmastability.stats.bounds import confidence_bound
from openpharmastability.stats.poolability import test_poolability as run_poolability
from openpharmastability.stats.regression import fit_models


def test_strict_schema_requires_eight_fields_and_preserves_extra_columns(
    strict_csv_frame: pd.DataFrame,
) -> None:
    result = validate_strict_csv(strict_csv_frame)

    assert all(column in result.columns for column in STRICT_CSV_COLUMNS)
    assert result["source_note"].tolist() == ["stability chamber"] * len(result)
    assert set(result["condition"]) == {"25C/60RH"}
    assert result is not strict_csv_frame
    assert strict_csv_frame["condition"].iloc[0] == "25°C/60%RH"


@pytest.mark.parametrize(
    ("direction", "blank_column", "finite_column"),
    [
        ("increasing", "lower_spec", "upper_spec"),
        ("decreasing", "upper_spec", "lower_spec"),
    ],
)
def test_strict_schema_allows_blank_unused_spec_side(
    strict_csv_frame: pd.DataFrame,
    direction: str,
    blank_column: str,
    finite_column: str,
) -> None:
    frame = strict_csv_frame.copy()
    frame["direction"] = direction
    frame[blank_column] = None

    result = validate_strict_csv(frame)

    assert result[blank_column].isna().all()
    assert result[finite_column].notna().all()


@pytest.mark.parametrize(
    ("direction", "blank_column", "finite_column"),
    [
        ("increasing", "lower_spec", "upper_spec"),
        ("decreasing", "upper_spec", "lower_spec"),
    ],
)
def test_load_strict_csv_allows_blank_unused_spec_side(
    strict_csv_frame: pd.DataFrame,
    tmp_path: Path,
    direction: str,
    blank_column: str,
    finite_column: str,
) -> None:
    frame = strict_csv_frame.copy()
    frame["direction"] = direction
    frame[blank_column] = None
    path = tmp_path / "one_sided.csv"
    frame.to_csv(path, index=False)

    result = load_strict_csv(str(path))

    assert result[blank_column].isna().all()
    assert result[finite_column].notna().all()


def test_strict_schema_requires_both_specs_for_bidirectional(
    strict_csv_frame: pd.DataFrame,
) -> None:
    frame = strict_csv_frame.copy()
    frame["direction"] = Direction.BIDIRECTIONAL.value
    frame["lower_spec"] = None

    with pytest.raises(ValueError, match="row 2: bidirectional direction requires"):
        validate_strict_csv(frame)


def test_strict_schema_accepts_only_direction_enum_values(
    strict_csv_frame: pd.DataFrame,
) -> None:
    supported = {direction.value for direction in Direction}
    assert supported == {"decreasing", "increasing", "bidirectional", "unknown"}
    assert "two-sided" not in supported

    for direction in supported:
        frame = strict_csv_frame.copy()
        frame["direction"] = direction
        validate_strict_csv(frame)

    invalid = strict_csv_frame.copy()
    invalid["direction"] = "two-sided"
    with pytest.raises(ValueError, match="unsupported direction"):
        validate_strict_csv(invalid)


def test_strict_schema_reports_source_rows_and_invalid_content(
    strict_csv_frame: pd.DataFrame,
) -> None:
    frame = strict_csv_frame.copy()
    frame["time_months"] = frame["time_months"].astype(object)
    frame["value"] = frame["value"].astype(object)
    frame.loc[frame.index[0], "batch"] = "  "
    frame.loc[frame.index[1], "time_months"] = "not numeric"
    frame.loc[frame.index[2], "value"] = np.inf
    frame.loc[frame.index[3], "direction"] = "two-sided"

    with pytest.raises(ValueError) as exc_info:
        validate_strict_csv(frame)

    message = str(exc_info.value)
    assert "row 2: batch must not be blank" in message
    assert "row 3: time_months must be a finite number" in message
    assert "row 4: value must be a finite number" in message
    assert "row 5: unsupported direction" in message


def test_strict_schema_reports_missing_columns_and_spec_order(
    strict_csv_frame: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="missing required column"):
        validate_strict_csv(strict_csv_frame.drop(columns=["direction"]))

    reversed_limits = strict_csv_frame.copy()
    reversed_limits.loc[:, "lower_spec"] = 111.0
    with pytest.raises(ValueError, match="lower_spec must not exceed upper_spec"):
        validate_strict_csv(reversed_limits)


def test_load_strict_csv_is_opt_in_and_returns_normalized_rows(
    strict_csv_frame: pd.DataFrame, tmp_path: Path
) -> None:
    path = tmp_path / "strict.csv"
    strict_csv_frame.to_csv(path, index=False)

    strict = load_strict_csv(str(path))
    assert len(strict) == len(strict_csv_frame)
    assert set(strict["condition"]) == {"25C/60RH"}
    pd.testing.assert_frame_equal(load_csv(str(path)), pd.read_csv(path))

    raw_only = tmp_path / "raw.csv"
    pd.DataFrame({"other": [1]}).to_csv(raw_only, index=False)
    assert list(load_csv(str(raw_only)).columns) == ["other"]
    with pytest.raises(ValueError, match="missing required column"):
        load_strict_csv(str(raw_only))


def test_load_strict_csv_rejects_duplicate_raw_headers_without_changing_load_csv(
    strict_csv_frame: pd.DataFrame, tmp_path: Path
) -> None:
    duplicate_headers = strict_csv_frame.rename(
        columns={"source_note": "batch"}
    )
    path = tmp_path / "duplicate_headers.csv"
    duplicate_headers.to_csv(path, index=False)

    with pytest.raises(ValueError, match="duplicate raw header.*batch"):
        load_strict_csv(str(path))

    raw = load_csv(str(path))
    assert "batch.1" in raw.columns
    assert raw["batch"].tolist() == strict_csv_frame["batch"].tolist()


def test_strict_csv_output_uses_existing_poolability_and_bounds(
    strict_csv_frame: pd.DataFrame,
) -> None:
    strict = validate_strict_csv(strict_csv_frame)
    data = validate_and_select(
        strict, attribute="assay", condition="25C/60RH"
    )
    fits = fit_models(data)
    poolability = run_poolability(fits, data)

    assert poolability.decision is Poolability.PARTIAL
    fit = fits[ModelKind.COMMON_SLOPE]
    assert fit.params["b1"] == pytest.approx(-0.3, abs=0.01)
    assert np.isfinite(confidence_bound(fit, 6.0, "lower"))
