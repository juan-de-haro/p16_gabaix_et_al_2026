"""S12-only 2022Q4 binary-holdings SVD and relative valuation pilot.

Run: python -m valuation.s12_svd_pilot
Writes a new local, git-ignored output directory for each run. This is an
exploratory transductive single-quarter exercise, not the paper's final model.
"""

import argparse
import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from sklearn.decomposition import PCA, TruncatedSVD

from settings import config
from valuation.relative_valuation import evaluate


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_embeddings(
    holdings,
    firms,
    quarter="2022Q4",
    dimensions=4,
    seed=32800,
    min_degree=20,
    method="binary_svd_pilot",
    return_details=False,
):
    """Fit a binary SVD after restricting to eligible firms and iterative pruning."""
    required = {"quarter", "investor_id", "permco", "dollar_holding"}
    if required - set(holdings) or {"quarter", "permco"} - set(firms):
        raise ValueError("Missing required holdings or firm keys")
    if dimensions < 1 or min_degree < 1:
        raise ValueError("dimensions and min_degree must be positive")
    if method not in {"binary_svd_pilot", "binary_centered_pca"}:
        raise ValueError("Unknown binary method")
    end = pd.Period(quarter, freq="Q").end_time.normalize()
    h = holdings[list(sorted(required))].copy()
    f = firms.copy()
    h["quarter"] = pd.to_datetime(h.quarter, errors="raise")
    f["quarter"] = pd.to_datetime(f.quarter, errors="raise")
    h, f = h.loc[h.quarter.eq(end)].copy(), f.loc[f.quarter.eq(end)].copy()
    if h.empty or f.empty:
        raise ValueError("No holdings or firms for selected quarter")
    if h[["investor_id", "permco"]].isna().any().any() or f.permco.isna().any():
        raise ValueError("Null keys are not allowed")
    for df in (h, f):
        ids = pd.to_numeric(df.permco, errors="raise")
        if not np.isfinite(ids).all() or (ids <= 0).any() or (ids % 1 != 0).any():
            raise ValueError("permco must be positive integers")
        df["permco"] = ids.astype("int64")
    h["investor_id"] = h.investor_id.astype(str)
    if (
        h.investor_id.str.strip().eq("").any()
        or not h.investor_id.str.startswith("s12_").all()
    ):
        raise ValueError("Expected nonempty S12-prefixed investor IDs")
    value = pd.to_numeric(h.dollar_holding, errors="raise")
    if not np.isfinite(value).all() or (value <= 0).any():
        raise ValueError("Dollar holdings must be positive and finite")
    if (
        h.duplicated(["quarter", "investor_id", "permco"]).any()
        or f.duplicated(["quarter", "permco"]).any()
    ):
        raise ValueError("Duplicate holdings or firm keys")
    raw_counts = {
        "positions": len(h),
        "investors": h.investor_id.nunique(),
        "firms": h.permco.nunique(),
    }
    h = h.loc[h.permco.isin(f.permco)].copy()
    firm_screen = {
        "positions": len(h),
        "investors": h.investor_id.nunique(),
        "firms": h.permco.nunique(),
    }
    rounds = 0
    while not h.empty:
        before = len(h)
        h = h.loc[h.groupby("investor_id").permco.transform("size").ge(min_degree)]
        h = h.loc[h.groupby("permco").investor_id.transform("size").ge(min_degree)]
        rounds += 1
        if len(h) == before:
            break
    if h.empty:
        raise ValueError("No holdings remain after iterative degree filtering")
    investors = pd.Index(sorted(h.investor_id.unique()))
    companies = pd.Index(sorted(h.permco.unique()))
    if dimensions >= min(len(investors), len(companies)):
        raise ValueError("SVD dimensions must be below matrix dimensions")
    rows = investors.get_indexer(h.investor_id)
    cols = companies.get_indexer(h.permco)
    matrix = coo_matrix(
        (np.ones(len(h)), (rows, cols)), shape=(len(investors), len(companies))
    ).tocsr()
    if method == "binary_svd_pilot":
        model = TruncatedSVD(n_components=dimensions, n_iter=7, random_state=seed)
    else:
        # PCA centers each company column without requiring a dense matrix.
        model = PCA(n_components=dimensions, svd_solver="arpack", random_state=seed)
    scores = model.fit_transform(matrix)
    singular_values = model.singular_values_
    if (singular_values <= np.finfo(float).eps * max(matrix.shape)).any():
        raise ValueError("Requested factors include a numerically zero singular value")
    # X (or centered X) ≈ (U sqrt(S))(V sqrt(S))'.
    vectors = model.components_.T * np.sqrt(singular_values)
    investor_vectors = scores / np.sqrt(singular_values)
    investor_result = pd.DataFrame(
        investor_vectors, columns=[f"emb_{i}" for i in range(dimensions)]
    )
    investor_result.insert(0, "investor_id", investors.to_numpy())
    investor_result.insert(0, "quarter", end)
    result = pd.DataFrame(vectors, columns=[f"emb_{i}" for i in range(dimensions)])
    result.insert(0, "permco", companies.to_numpy())
    result.insert(0, "quarter", end)
    selected_firms = (
        f.loc[f.permco.isin(companies)].sort_values("permco").reset_index(drop=True)
    )
    audit = {
        "quarter": str(pd.Period(quarter, freq="Q")),
        "source": "S12 only",
        "raw": raw_counts,
        "after_firm_characteristics_screen": firm_screen,
        "after_iterative_degree_filter": {
            "positions": len(h),
            "investors": len(investors),
            "firms": len(companies),
            "iterations": rounds,
            "minimum_degree": min_degree,
        },
        "method": method,
        "centering": "none" if method == "binary_svd_pilot" else "company column means",
        "factor_scaling": "investor U * sqrt(S), firm V * sqrt(S)",
        "dimensions": dimensions,
        "seed": seed,
        "singular_values": model.singular_values_.tolist(),
        "limitations": (
            "provisional S12-only sample; union-derived firm characteristics; "
            "concentration rule not applied; embeddings use full-quarter holdings "
            "including valuation test firms; not a forecasting or paper "
            "replication result"
        ),
    }
    if return_details:
        return (
            result,
            selected_firms,
            audit,
            investor_result,
            h.sort_values(["quarter", "investor_id", "permco"]).reset_index(drop=True),
        )
    return result, selected_firms, audit


def run(
    holdings_path,
    firm_path,
    output_root,
    quarter="2022Q4",
    dimensions=4,
    seed=32800,
    min_degree=20,
):
    holdings_path, firm_path = Path(holdings_path), Path(firm_path)
    holdings = pd.read_parquet(holdings_path)
    firm_input = pd.read_parquet(firm_path)
    outputs = {}
    for method in ("binary_svd_pilot", "binary_centered_pca"):
        emb, selected, model_audit, investor_emb, prepared = build_embeddings(
            holdings,
            firm_input,
            quarter,
            dimensions,
            seed,
            min_degree,
            method=method,
            return_details=True,
        )
        metrics, predictions, valuation_metadata = evaluate(
            selected, quarter, emb, seed
        )
        outputs[method] = (
            emb,
            selected,
            model_audit,
            investor_emb,
            prepared,
            metrics,
            predictions,
            valuation_metadata,
        )
    embeddings, firms, audit, _, prepared, metrics, predictions, valuation_metadata = (
        outputs["binary_svd_pilot"]
    )
    other = outputs["binary_centered_pca"]
    if not firms[["quarter", "permco"]].equals(other[1][["quarter", "permco"]]):
        raise ValueError("Binary models must use the same firm sample")
    if not prepared.equals(other[4]):
        raise ValueError("Binary models must use the same holdings sample")
    split_columns = ["quarter", "permco", "split"]
    if not predictions[split_columns].equals(other[6][split_columns]):
        raise ValueError("Binary models must use the same valuation split")
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_"
        + uuid.uuid4().hex[:8]
    )
    dest = (
        Path(output_root) / "s12_svd_pilot" / str(pd.Period(quarter, freq="Q")) / run_id
    )
    dest.mkdir(parents=True, exist_ok=False)
    embeddings.to_parquet(dest / "firm_embeddings.parquet", index=False)
    firms.to_parquet(dest / "firm_sample.parquet", index=False)
    metrics.to_csv(dest / "valuation_metrics.csv", index=False)
    # Local derived holdings are shared input for the future RS-L-Min implementation.
    prepared.to_parquet(dest / "rs_l_min_input_holdings.parquet", index=False)
    comparison = []
    for method, (
        emb,
        _,
        model_audit,
        investor_emb,
        _,
        scores,
        preds,
        meta,
    ) in outputs.items():
        model_dir = dest / method
        model_dir.mkdir()
        emb.to_parquet(model_dir / "firm_embeddings.parquet", index=False)
        investor_emb.to_parquet(model_dir / "investor_embeddings.parquet", index=False)
        scores.to_csv(model_dir / "valuation_metrics.csv", index=False)
        preds.to_parquet(model_dir / "valuation_predictions.parquet", index=False)
        (model_dir / "model_metadata.json").write_text(
            json.dumps({"model": model_audit, "valuation": meta}, indent=2),
            encoding="utf-8",
        )
        comparison.append(scores.assign(embedding_method=method))
    pd.concat(comparison, ignore_index=True).to_csv(
        dest / "binary_comparison.csv", index=False
    )
    predictions.to_parquet(dest / "valuation_predictions.parquet", index=False)
    audit["inputs"] = {
        "holdings_path": str(holdings_path.resolve()),
        "holdings_sha256": _sha256(holdings_path),
        "firm_path": str(firm_path.resolve()),
        "firm_sha256": _sha256(firm_path),
    }
    audit["valuation"] = valuation_metadata
    audit["valuation"]["sample_source"] = (
        "S12-only pilot, firm characteristics initially constructed on "
        "provisional S12/S34 union"
    )
    audit["valuation"]["status"] = audit["limitations"]
    (dest / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return dest, metrics, audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    data = Path(config("DATA_DIR"))
    parser.add_argument(
        "--holdings", type=Path, default=data / "clean/s12/2022Q4/holdings_s12.parquet"
    )
    parser.add_argument(
        "--firms",
        type=Path,
        default=data
        / "clean/firm_characteristics/2022Q4/firm_quarterly_provisional.parquet",
    )
    parser.add_argument("--output-root", type=Path, default=Path(config("OUTPUT_DIR")))
    parser.add_argument("--quarter", default="2022Q4")
    parser.add_argument("--dimensions", type=int, default=4)
    parser.add_argument("--seed", type=int, default=32800)
    parser.add_argument("--min-degree", type=int, default=20)
    args = parser.parse_args()
    destination, metrics, audit = run(
        args.holdings,
        args.firms,
        args.output_root,
        args.quarter,
        args.dimensions,
        args.seed,
        args.min_degree,
    )
    print("Output:", destination)
    print("Sample:", audit["after_iterative_degree_filter"])
    print(metrics.to_string(index=False))
