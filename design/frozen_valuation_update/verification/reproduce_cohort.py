"""Recompute the common firm count for the frozen 2022Q4 valuation update.

Run from a licensed local checkout. Only aggregate counts are printed.
With --predictions-root, also check the company sets and splits retained by a
private run of the single-quarter pilot. No identifier lists are written.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ("rs_binary", "rs_ranks", "rs_l_0", "rs_l_min")
QUARTERS = pd.period_range("2023Q1", "2025Q4", freq="Q")
DIMS = [f"emb_{k}" for k in range(4)]


def keys(path, quarter, extra=()):
    frame = pd.read_parquet(path, columns=["quarter", "permco", *extra])
    end = pd.Period(quarter, freq="Q").end_time.normalize()
    if frame.empty or not pd.to_datetime(frame["quarter"]).eq(end).all():
        raise ValueError(f"Missing or misdated input for {quarter}")
    if frame.permco.isna().any() or not frame.permco.is_unique:
        raise ValueError(f"Company keys missing or duplicated in {quarter}")
    return frame


def audit(data_dir, firm_dir, predictions_root=None, q1_predictions=None):
    if q1_predictions and not predictions_root:
        raise ValueError("--q1-predictions requires --predictions-root")
    frozen = {}
    for model in MODELS:
        path = data_dir / "embeddings" / model / "asset" / "2022Q4.parquet"
        x = keys(path, "2022Q4", DIMS)
        valid = np.isfinite(x[DIMS].to_numpy(dtype=float)).all(axis=1)
        frozen[model] = set(x.loc[valid, "permco"])
    matched = []
    counts = {}
    checked = 0
    for period in QUARTERS:
        quarter = str(period)
        eligible = set(keys(firm_dir / f"{quarter}.parquet", quarter).permco)
        common = None
        first_train = None
        for model in MODELS:
            expected = eligible & frozen[model]
            if common is None:
                common = expected
            elif expected != common:
                raise ValueError(f"Models use different company sets in {quarter}")
            if predictions_root:
                pred_dir = (
                    q1_predictions
                    if q1_predictions and quarter == "2023Q1"
                    else predictions_root / quarter
                )
                pred = keys(
                    pred_dir / model / "predictions.parquet", quarter, ["split"]
                )
                if set(pred["split"]) != {"train", "test"}:
                    raise ValueError(f"Invalid split in {quarter} {model}")
                train = set(pred.loc[pred["split"].eq("train"), "permco"])
                test = set(pred.loc[pred["split"].eq("test"), "permco"])
                if (train & test) or (train | test) != expected:
                    raise ValueError(f"Saved companies disagree in {quarter} {model}")
                if first_train is None:
                    first_train = train
                elif first_train != train:
                    raise ValueError(f"Split differs across models in {quarter}")
                checked += 1
        matched.append(common)
        counts[quarter] = {"eligible": len(eligible), "matched": len(common)}
        if first_train is not None:
            counts[quarter].update(
                train=len(first_train), test=len(common - first_train)
            )
    return {
        "quarters_checked": len(QUARTERS),
        "models_checked": len(MODELS),
        "private_prediction_files_checked": checked,
        "matched_every_quarter": len(set.intersection(*matched)),
        "matched_first_and_last": len(matched[0] & matched[-1]),
        "matched_in_at_least_one_quarter": len(set.union(*matched)),
        "by_quarter": counts,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True, type=Path, help="Root with embeddings/")
    p.add_argument(
        "--firm-dir", type=Path, help="Defaults to DATA_DIR/preprocessed/firm_quarterly"
    )
    p.add_argument(
        "--predictions-root",
        type=Path,
        help="Optional private QUARTER/MODEL result tree",
    )
    p.add_argument(
        "--q1-predictions",
        type=Path,
        help="Optional separate private directory of Q1 MODEL results",
    )
    a = p.parse_args()
    firm_dir = a.firm_dir or a.data_dir / "preprocessed" / "firm_quarterly"
    print(
        json.dumps(
            audit(a.data_dir, firm_dir, a.predictions_root, a.q1_predictions), indent=2
        )
    )
