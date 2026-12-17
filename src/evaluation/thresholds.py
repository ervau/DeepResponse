"""Per-drug binary thresholds, fitted on training data only.

A single global cut-off makes the binary metrics degenerate on organoid panels:
most models are resistant to most drugs, so a constant "resistant" prediction
scores very high while learning nothing, and drugs with no sensitive model carry
no signal at all. A per-drug waterfall cut-off gives every drug both classes.

Thresholds must be fitted on the training split alone and then applied verbatim
to validation, test and any external set. Fitting them on the data being scored
leaks the labels and inflates every classification metric.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

#: Below this many observations a drug keeps the fallback threshold.
MIN_SAMPLES_PER_DRUG = 5

#: |r| between the sorted response curve and its rank at or above which the
#: curve counts as a straight line, so it has no elbow to cut at.
LINEARITY_R = 0.95

THRESHOLD_COLUMNS = ("drug", "threshold", "n", "method")


def _waterfall_cut(values: np.ndarray) -> tuple[float, str]:
    """Return the waterfall cut-off for one drug and the rule that produced it.

    The response values are sorted from most to least sensitive and normalised
    into the unit square. The cut-off is the value furthest from the straight
    line joining the two extremes. When the curve is already close to that
    line there is no elbow to find, and the median is used instead.
    """
    ordered = np.sort(values)[::-1]
    n = ordered.shape[0]
    spread = float(ordered[0] - ordered[-1])
    if spread <= 0.0:
        return float(np.median(ordered)), "degenerate"

    x = np.linspace(0.0, 1.0, n)
    y = (ordered - ordered[-1]) / spread

    correlation = float(np.corrcoef(x, y)[0, 1])
    if abs(correlation) >= LINEARITY_R:
        return float(np.median(ordered)), "linear_median"

    # Perpendicular distance from each point to the line through the extremes.
    x0, y0, x1, y1 = x[0], y[0], x[-1], y[-1]
    dx, dy = x1 - x0, y1 - y0
    norm = float(np.hypot(dx, dy))
    if norm <= 0.0:
        return float(np.median(ordered)), "degenerate"
    distance = np.abs(dy * (x - x0) - dx * (y - y0)) / norm
    return float(ordered[int(np.argmax(distance))]), "waterfall"


def fit_drug_thresholds(
    frame: pd.DataFrame,
    *,
    target_col: str = "pic50",
    drug_col: str = "drug_name",
    fallback: float,
    min_samples: int = MIN_SAMPLES_PER_DRUG,
) -> pd.DataFrame:
    """Fit one threshold per drug on *frame*, which must be the training split."""
    if target_col not in frame.columns or drug_col not in frame.columns:
        raise ValueError(
            f"Need columns {drug_col!r} and {target_col!r} to fit drug thresholds; "
            f"got {list(frame.columns)}"
        )

    rows = []
    for drug, group in frame.groupby(drug_col, sort=True):
        values = group[target_col].to_numpy(dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.shape[0] < min_samples:
            rows.append((str(drug), float(fallback), int(values.shape[0]), "fallback"))
            continue
        threshold, method = _waterfall_cut(values)
        rows.append((str(drug), threshold, int(values.shape[0]), method))

    table = pd.DataFrame(rows, columns=list(THRESHOLD_COLUMNS))
    if table.empty:
        raise ValueError("No drug produced a threshold; check the training split.")

    counts = table["method"].value_counts().to_dict()
    logging.info(
        "Fitted %d drug thresholds on %d training rows (%s).",
        len(table),
        len(frame),
        ", ".join(f"{method}={count}" for method, count in sorted(counts.items())),
    )
    return table


def save_drug_thresholds(table: pd.DataFrame, path: str | Path) -> Path:
    """Write the threshold table so later runs and reviewers can read it back."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    logging.info("Wrote %d drug thresholds to %s", len(table), out)
    return out


def load_drug_thresholds(path: str | Path) -> Dict[str, float]:
    """Read a threshold table written by :func:`save_drug_thresholds`."""
    table = pd.read_csv(path)
    missing = {"drug", "threshold"} - set(table.columns)
    if missing:
        raise ValueError(f"{path} is missing column(s): {sorted(missing)}")
    return {
        str(drug): float(threshold)
        for drug, threshold in zip(table["drug"], table["threshold"])
        if np.isfinite(threshold)
    }


def resolve_thresholds(
    drug_names: Iterable[object],
    thresholds: Optional[Dict[str, float]],
    *,
    fallback: float,
) -> np.ndarray:
    """Map each row's drug onto its threshold, using *fallback* for unseen drugs."""
    names = [str(name) for name in drug_names]
    if not thresholds:
        return np.full(len(names), float(fallback), dtype=np.float64)

    resolved = np.array(
        [float(thresholds.get(name, fallback)) for name in names], dtype=np.float64
    )
    unseen = sorted({name for name in names if name not in thresholds})
    if unseen:
        logging.warning(
            "%d drug(s) had no fitted threshold and fell back to %.4f: %s%s",
            len(unseen),
            fallback,
            ", ".join(unseen[:5]),
            "..." if len(unseen) > 5 else "",
        )
    return resolved
