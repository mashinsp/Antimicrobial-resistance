"""
baselines.py
============
Train and evaluate all non-GNN baseline models against the
time-split AMR dataset produced by preprocess.py.

Baselines
---------
1. LogisticRegression (L1)  — gene presence/absence only
2. XGBoost                  — gene PA + MLST + genome metadata
3. RandomForest             — gene PA + metadata (interpretable)

Outputs
-------
  data/processed/baseline_results.csv   — per-split metrics table
  data/processed/baseline_models/       — serialised model files

Run
---
  python src/baselines.py --config configs/pipeline_config.yaml --data-dir .
"""

import argparse
import json
import logging
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

log = logging.getLogger("baselines")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)


# ── config ───────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── feature builders ─────────────────────────────────────────────────────────

GENE_FAMILY_COLS = [
    "carbapenem", "esbl_cephalosporin", "fluoroquinolone",
    "aminoglycoside", "colistin", "other_beta_lactam",
]

METADATA_COLS = [
    "genome_size_mb", "gc_content", "Contigs", "contig_n50",
    "checkm_completeness", "is_high_risk_st",
]

TARGET_COL = "carbapenem_resistant"

def _leakage_gene_cols(target_col: str) -> set[str]:
    """
    Prevent trivial leakage when the target is a deterministic function of a gene-family flag.

    Example:
      target: carbapenem_resistant = (carbapenem == 1)
      => drop feature column "carbapenem" from baseline inputs.
    """
    if target_col.endswith("_resistant"):
        return {target_col.removesuffix("_resistant")}
    return set()


def get_feature_sets(df: pd.DataFrame) -> dict:
    """Return dict of feature-set name → numpy X array."""
    sets = {}

    # 1. Gene presence/absence only
    leak_cols = _leakage_gene_cols(TARGET_COL)
    gene_cols = [c for c in GENE_FAMILY_COLS if (c in df.columns and c not in leak_cols)]
    sets["gene_pa"] = df[gene_cols].fillna(0).values.astype(np.float32)

    # 2. Gene PA + metadata numerics
    meta_cols = [c for c in METADATA_COLS if c in df.columns]
    sets["gene_pa_meta"] = np.hstack([
        df[gene_cols].fillna(0).values,
        df[meta_cols].fillna(df[meta_cols].median()).values,
    ]).astype(np.float32)

    # 3. Gene PA + metadata + ST one-hot (top 20 STs, rest = "other")
    if "st" in df.columns:
        top_sts = df["st"].value_counts().nlargest(20).index
        st_encoded = df["st"].where(df["st"].isin(top_sts), other="other")
        st_dummies = pd.get_dummies(st_encoded, prefix="st").values
        sets["gene_pa_meta_st"] = np.hstack([
            sets["gene_pa_meta"], st_dummies
        ]).astype(np.float32)
    else:
        sets["gene_pa_meta_st"] = sets["gene_pa_meta"]

    return sets


def get_labels(df: pd.DataFrame) -> np.ndarray:
    return df[TARGET_COL].fillna(0).values.astype(int)


# ── evaluation ───────────────────────────────────────────────────────────────

def evaluate(model, X: np.ndarray, y: np.ndarray, split_name: str) -> dict:
    """Compute all evaluation metrics for one model × split combination."""
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "split": split_name,
        "n_samples": len(y),
        "n_positive": int(y.sum()),
        "prevalence": float(y.mean()),
        "auroc": float(roc_auc_score(y, y_prob)),
        "auprc": float(average_precision_score(y, y_prob)),
        "f1_macro": float(f1_score(y, y_pred, average="macro")),
        "brier_score": float(brier_score_loss(y, y_prob)),
    }

    # Expected calibration error (15 bins)
    fraction_pos, mean_pred = calibration_curve(y, y_prob, n_bins=15, strategy="uniform")
    ece = float(np.mean(np.abs(fraction_pos - mean_pred)))
    metrics["ece"] = ece

    return metrics


# ── model definitions ─────────────────────────────────────────────────────────

def build_models(cfg: dict) -> dict:
    """Return dict of model_name → sklearn Pipeline."""
    seed = cfg["runtime"]["random_seed"]

    models = {
        "lr_gene_pa": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                penalty="l1", solver="liblinear", C=0.1,
                max_iter=1000, random_state=seed,
            )),
        ]),
        "lr_gene_pa_meta": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                penalty="l1", solver="liblinear", C=0.1,
                max_iter=1000, random_state=seed,
            )),
        ]),
        "rf_gene_pa_meta": RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=5,
            class_weight="balanced", random_state=seed, n_jobs=-1,
        ),
    }

    if HAS_XGB:
        models["xgb_gene_pa_meta_st"] = XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=1,  # dataset is balanced
            eval_metric="logloss", use_label_encoder=False,
            random_state=seed, n_jobs=-1, verbosity=0,
        )
    else:
        log.warning("XGBoost not installed — skipping xgb baseline. pip install xgboost")

    return models


# ── feature-set routing ───────────────────────────────────────────────────────

# Which feature set each model should use
MODEL_FEATURE_MAP = {
    "lr_gene_pa":            "gene_pa",
    "lr_gene_pa_meta":       "gene_pa_meta",
    "rf_gene_pa_meta":       "gene_pa_meta",
    "xgb_gene_pa_meta_st":   "gene_pa_meta_st",
}


# ── train + evaluate loop ─────────────────────────────────────────────────────

def run_baselines(
    splits: dict[str, pd.DataFrame],
    cfg: dict,
    output_dir: Path,
) -> pd.DataFrame:
    """
    Train each model on train split, evaluate on all splits.
    Returns a tidy DataFrame of metrics.
    """
    models = build_models(cfg)
    results = []
    model_dir = output_dir / "baseline_models"
    model_dir.mkdir(parents=True, exist_ok=True)

    train_df = splits["train"]
    train_feats = get_feature_sets(train_df)
    train_y = get_labels(train_df)

    log.info(f"Training on {len(train_df):,} isolates (year ≤ {int(train_df['year'].max())})")

    for model_name, model in models.items():
        feat_key = MODEL_FEATURE_MAP.get(model_name, "gene_pa_meta")
        X_train = train_feats[feat_key]

        log.info(f"  Training {model_name} (features: {feat_key}, dim: {X_train.shape[1]}) …")
        model.fit(X_train, train_y)

        # Evaluate on every split
        for split_name, split_df in splits.items():
            if len(split_df) == 0:
                continue
            split_feats = get_feature_sets(split_df)
            X_eval = split_feats[feat_key]
            # Align feature dimensions (ST dummies may differ across splits)
            if X_eval.shape[1] != X_train.shape[1]:
                log.warning(
                    f"    Feature dim mismatch {split_name}: "
                    f"train={X_train.shape[1]}, eval={X_eval.shape[1]} — padding"
                )
                # Pad or trim to match train
                diff = X_train.shape[1] - X_eval.shape[1]
                if diff > 0:
                    X_eval = np.hstack([X_eval, np.zeros((len(X_eval), diff))])
                else:
                    X_eval = X_eval[:, : X_train.shape[1]]

            y_eval = get_labels(split_df)
            try:
                m = evaluate(model, X_eval, y_eval, split_name)
                m["model"] = model_name
                m["feature_set"] = feat_key
                results.append(m)
                log.info(
                    f"    {split_name:<22s} AUROC={m['auroc']:.3f}  "
                    f"AUPRC={m['auprc']:.3f}  F1={m['f1_macro']:.3f}  "
                    f"Brier={m['brier_score']:.3f}  ECE={m['ece']:.3f}"
                )
            except Exception as e:
                log.warning(f"    Could not evaluate {model_name} on {split_name}: {e}")

        # Save model
        model_path = model_dir / f"{model_name}.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        log.info(f"  Saved → {model_path}")

    results_df = pd.DataFrame(results)
    return results_df


# ── feature importance ────────────────────────────────────────────────────────

def extract_feature_importance(
    models: dict,
    train_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Extract and save top feature importances for interpretable models."""
    train_feats = get_feature_sets(train_df)
    gene_cols = [c for c in GENE_FAMILY_COLS if c in train_df.columns]
    meta_cols = [c for c in METADATA_COLS if c in train_df.columns]
    feature_names_pa_meta = gene_cols + meta_cols

    for model_name, model in models.items():
        if model_name == "rf_gene_pa_meta":
            clf = model if not hasattr(model, "named_steps") else model
            if hasattr(clf, "feature_importances_"):
                imp = pd.Series(
                    clf.feature_importances_,
                    index=feature_names_pa_meta[: len(clf.feature_importances_)],
                ).sort_values(ascending=False)
                out = output_dir / "rf_feature_importance.csv"
                imp.to_csv(out, header=["importance"])
                log.info(f"Feature importance saved → {out}")
                log.info(f"  Top 10:\n{imp.head(10).to_string()}")


# ── main ──────────────────────────────────────────────────────────────────────

def main(config_path: str, data_dir: str = ".") -> None:
    cfg = load_config(config_path)
    splits_dir = Path(data_dir) / cfg["paths"]["splits_dir"]
    proc_dir   = Path(data_dir) / cfg["paths"]["processed_dir"]

    # Load splits
    split_names = ["train", "val", "test", "test_no_lineage", "geo_holdout", "lineage_holdout"]
    splits = {}
    for name in split_names:
        p = splits_dir / f"{name}.csv"
        if p.exists():
            splits[name] = pd.read_csv(p)
            log.info(f"Loaded split '{name}': {len(splits[name]):,} rows")
        else:
            log.warning(f"Split file not found: {p}")

    if "train" not in splits:
        log.error("train split not found — run preprocess.py first")
        return

    # Train + evaluate
    results_df = run_baselines(splits, cfg, proc_dir)

    # Save results
    results_path = proc_dir / "baseline_results.csv"
    results_df.to_csv(results_path, index=False)
    log.info(f"\nBaseline results saved → {results_path}")

    # Print pivot table summary
    # ASCII separators to avoid Windows console encoding issues.
    print("\n-- Baseline AUROC summary (rows=model, cols=split) --")
    pivot = results_df.pivot_table(
        index="model", columns="split", values="auroc", aggfunc="first"
    )
    print(pivot.round(3).to_string())

    print("\n-- Baseline AUPRC summary --")
    pivot2 = results_df.pivot_table(
        index="model", columns="split", values="auprc", aggfunc="first"
    )
    print(pivot2.round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AMR baseline models")
    parser.add_argument("--config", default="configs/pipeline_config.yaml")
    parser.add_argument("--data-dir", default=".")
    args = parser.parse_args()
    main(args.config, args.data_dir)
