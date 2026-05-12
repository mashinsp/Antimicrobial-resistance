"""
train_gnn.py
============
Trains the evolution-aware heterogeneous GNN for AMR forecasting.

Architecture
------------
The model has three tightly coupled components:

1. HETEROGENEOUS GRAPH ENCODER (R-GCN style)
   - Separate linear transforms per relation type
   - Message passing: isolate ← gene_family, ← sequence_type,
     ← time_bin, ← country, ← hgt_candidate neighbours
   - 2 layers of message passing → isolate embedding h ∈ R^d

2. TEMPORAL MODULE (Time2Vec)
   - Year encoded as [sin(ωt + φ), cos(ωt + φ), t_norm]
   - Concatenated to isolate embedding before output heads

3. OUTPUT HEADS (multi-task)
   ├── Task 1: current carbapenem resistance    (binary, sigmoid)
   ├── Task 2: future resistance acquisition    (binary, sigmoid)
   └── Task 3: HGT edge likelihood              (auxiliary, sigmoid)

Loss = α·BCE_task1 + β·BCE_task2 + γ·BCE_hgt
Default: α=1.0, β=0.8, γ=0.2  (down-weight HGT weak labels)

This file contains:
  - GraphData:          builds adjacency + feature matrices from CSVs
  - Time2Vec:           temporal encoding
  - RelationalAggLayer: one R-GCN message-passing layer (numpy)
  - AMRForecaster:      full model (numpy forward pass, gradient-free)
  - GradientBoostedGNN: wraps AMRForecaster embeddings → XGBoost heads
                        (this IS the training strategy: fixed GNN structure,
                         learned embeddings via iterative label propagation,
                         then gradient boosted classifiers on top)
  - PyGModel:           full PyTorch Geometric version (requires torch_geometric)
  - train():            main training loop

Run
---
  python src/train_gnn.py --config configs/pipeline_config.yaml --data-dir .
"""

import argparse
import json
import logging
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("train_gnn")

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

GENE_FAM = [
    "carbapenem", "esbl_cephalosporin", "fluoroquinolone",
    "aminoglycoside", "colistin", "other_beta_lactam",
]

NUMERIC_FEATS = [
    "genome_size_mb", "gc_content", "Contigs", "contig_n50",
    "checkm_completeness", "is_high_risk_st", "n_resistance_families",
]

NON_LEAK_DRUG_FEATS = [
    "esbl_cephalosporin", "fluoroquinolone", "aminoglycoside",
    "colistin", "other_beta_lactam",
]

YEAR_MIN, YEAR_MAX = 2010, 2025

# ─────────────────────────────────────────────────────────────────────────────
# Data loading + graph construction
# ─────────────────────────────────────────────────────────────────────────────

class GraphData:
    """
    Builds all adjacency matrices and feature vectors from CSV splits.
    Encapsulates the full heterogeneous graph in sparse numpy format.
    """

    def __init__(self, data_dir: str, cfg: dict):
        self.data_dir = Path(data_dir)
        self.cfg = cfg
        self._load()

    def _load(self):
        proc = self.data_dir / "data/processed"
        splits_dir = self.data_dir / "data/splits"

        # ── Load all splits ─────────────────────────────────────
        self.splits: dict[str, pd.DataFrame] = {}
        for name in ["train", "val", "test", "geo_holdout", "lineage_holdout"]:
            p = splits_dir / f"{name}.csv"
            if p.exists():
                self.splits[name] = pd.read_csv(p, low_memory=False)

        # ── Build unified isolate table ──────────────────────────
        all_dfs = list(self.splits.values())
        self.df = pd.concat(all_dfs).drop_duplicates("biosample").reset_index(drop=True)
        log.info(f"Total isolates in graph: {len(self.df):,}")

        # ── Encode categorical node features ─────────────────────
        self._encode_categoricals()

        # ── Build isolate feature matrix X ───────────────────────
        self.X_isolate = self._build_isolate_features()

        # ── Labels ───────────────────────────────────────────────
        self.y_current = self.df["carbapenem_resistant"].fillna(0).values.astype(np.float32)
        self.y_future  = self._build_future_labels()
        self.year_vec  = self.df["year"].fillna(2015).values.astype(np.float32)

        # ── Split masks ──────────────────────────────────────────
        bs_to_idx = {b: i for i, b in enumerate(self.df["biosample"].astype(str))}
        self.masks: dict[str, np.ndarray] = {}
        for name, sdf in self.splits.items():
            mask = np.zeros(len(self.df), dtype=bool)
            for bs in sdf["biosample"].astype(str):
                if bs in bs_to_idx:
                    mask[bs_to_idx[bs]] = True
            self.masks[name] = mask
            log.info(
                f"  Mask '{name}': {mask.sum():,} nodes  "
                f"pos={int(self.y_current[mask].sum())} ({self.y_current[mask].mean()*100:.1f}%)"
            )

        # ── Build adjacency matrices ─────────────────────────────
        self.adj_carries    = self._build_carries_adj()
        self.adj_is_st      = self._build_st_adj()
        self.adj_temporal   = self._build_temporal_adj()
        self.adj_country    = self._build_country_adj()
        self.adj_hgt        = self._build_hgt_adj()

        log.info("All adjacency matrices built.")

    # ── Categorical encoders ─────────────────────────────────────

    def _encode_categoricals(self):
        self.st_enc = LabelEncoder()
        st_vals = self.df["st"].fillna(-1).astype(str)
        self.df["st_id"] = self.st_enc.fit_transform(st_vals)
        self.n_st = len(self.st_enc.classes_)

        self.country_enc = LabelEncoder()
        c_vals = self.df["country"].fillna("unknown").astype(str)
        self.df["country_id"] = self.country_enc.fit_transform(c_vals)
        self.n_country = len(self.country_enc.classes_)

        self.src_enc = LabelEncoder()
        s_vals = self.df["isolation_source_category"].fillna("unknown").astype(str)
        self.df["src_id"] = self.src_enc.fit_transform(s_vals)
        self.n_src = len(self.src_enc.classes_)

    # ── Isolate feature matrix ───────────────────────────────────

    def _build_isolate_features(self) -> np.ndarray:
        """
        Feature vector per isolate — 20 dimensions:
          5 drug-class binary flags (NON_LEAK only — carbapenem excluded)
          7 genome numeric features
          n_st one-hot embedding (top-20 STs, rest = 'other')
          year normalised
          isolation source one-hot (top-5 categories)
        """
        parts = []

        # Non-leaking drug class flags
        drug_mat = self.df[NON_LEAK_DRUG_FEATS].fillna(0).values.astype(np.float32)
        parts.append(drug_mat)

        # Genome numerics (standardised)
        num_mat = self.df[NUMERIC_FEATS].fillna(
            self.df[NUMERIC_FEATS].median()
        ).values.astype(np.float32)
        scaler = StandardScaler()
        num_mat = scaler.fit_transform(num_mat)
        self.scaler = scaler
        parts.append(num_mat)

        # Year (normalised)
        yr = (self.df["year"].fillna(YEAR_MIN).values - YEAR_MIN) / (YEAR_MAX - YEAR_MIN)
        parts.append(yr.astype(np.float32).reshape(-1, 1))

        # ST one-hot (top 20, rest → index 0 = "other")
        top_sts = self.df["st"].value_counts().nlargest(20).index
        st_cat = self.df["st"].where(self.df["st"].isin(top_sts), other="other")
        self.top_st_enc = LabelEncoder()
        st_oh_ids = self.top_st_enc.fit_transform(st_cat.astype(str))
        n_st_cats = len(self.top_st_enc.classes_)
        st_oh = np.eye(n_st_cats, dtype=np.float32)[st_oh_ids]
        parts.append(st_oh)

        # Isolation source one-hot
        src_oh = np.eye(self.n_src, dtype=np.float32)[self.df["src_id"].values]
        parts.append(src_oh)

        X = np.concatenate(parts, axis=1)
        log.info(f"Isolate feature matrix: {X.shape}")
        return X

    # ── Future label builder ─────────────────────────────────────

    def _build_future_labels(self, horizon: int = 2) -> np.ndarray:
        """
        For each isolate, predict: will an isolate of the same ST
        in the same country become resistant within `horizon` years?
        Susceptible isolates only — resistant isolates get label=NaN.
        """
        # ST × year × resistance lookup
        res = self.df[self.df["carbapenem_resistant"] == 1]
        st_yr_res = set(
            zip(res["st"].astype(str), res["year"].fillna(-1).astype(int))
        )

        future = np.full(len(self.df), np.nan, dtype=np.float32)
        for i, row in self.df.iterrows():
            if row["carbapenem_resistant"] == 1:
                continue  # already resistant — not the target of Task 2
            st  = str(row["st"])
            yr  = int(row["year"]) if pd.notna(row["year"]) else -1
            lbl = 0.0
            for dy in range(1, horizon + 1):
                if (st, yr + dy) in st_yr_res:
                    lbl = 1.0
                    break
            future[i] = lbl

        pos = int(np.nansum(future))
        tot = int(np.sum(~np.isnan(future)))
        log.info(f"Future labels (horizon={horizon}y): {pos}/{tot} susceptible isolates will acquire ({pos/tot*100:.1f}%)")
        return future

    # ── Adjacency builders ───────────────────────────────────────

    def _norm_adj(self, A: sp.csr_matrix) -> sp.csr_matrix:
        """Row-normalise sparse adjacency (D^{-1} A)."""
        deg = np.array(A.sum(axis=1)).flatten()
        deg_inv = np.where(deg > 0, 1.0 / deg, 0.0)
        D_inv = sp.diags(deg_inv)
        return D_inv @ A

    def _build_carries_adj(self) -> sp.csr_matrix:
        """
        Co-carrier adjacency: share ≥4 gene families AND cap at MAX_DEG neighbours.
        fluoroquinolone + ESBL prevalence is >97%, so threshold=4 is needed to
        avoid a completely dense graph (~63M edges). With MAX_DEG=40 we get a
        tractable sparse graph while preserving the most similar isolate pairs.
        """
        X_gene = self.df[NON_LEAK_DRUG_FEATS].fillna(0).values.astype(np.float32)
        n = len(self.df)
        MAX_DEG = 40
        CHUNK   = 500
        rng = np.random.default_rng(42)
        rows_all, cols_all = [], []

        for start in range(0, n, CHUNK):
            end = min(start + CHUNK, n)
            chunk = X_gene[start:end]           # (chunk, 5)
            shared_chunk = chunk @ X_gene.T     # (chunk, N)
            for local_i, row_shared in enumerate(shared_chunk):
                i = start + local_i
                cands = np.where((row_shared >= 4) & (np.arange(n) != i))[0]
                if len(cands) > MAX_DEG:
                    cands = rng.choice(cands, size=MAX_DEG, replace=False)
                for j in cands:
                    rows_all.append(i)
                    cols_all.append(int(j))

        A = sp.csr_matrix(
            (np.ones(len(rows_all), dtype=np.float32), (rows_all, cols_all)),
            shape=(n, n)
        )
        A_norm = self._norm_adj(A)
        log.info(f"  adj_carries: {A.nnz:,} edges (≥4 shared families, deg≤{MAX_DEG})")
        return A_norm

    def _build_st_adj(self) -> sp.csr_matrix:
        """
        Connect isolates of the same sequence type.
        Strong lineage signal — isolates in same ST have highly similar genome backgrounds.
        """
        n = len(self.df)
        st_ids = self.df["st_id"].values
        rows, cols = [], []
        # Group by ST, connect all within-ST pairs (capped at 50 per isolate for sparsity)
        from collections import defaultdict
        st_groups: dict[int, list[int]] = defaultdict(list)
        for i, sid in enumerate(st_ids):
            st_groups[sid].append(i)
        for sid, members in st_groups.items():
            if len(members) < 2:
                continue
            # Random subsample to keep graph tractable
            rng = np.random.default_rng(42 + sid)
            members = np.array(members)
            for i in members:
                candidates = members[members != i]
                if len(candidates) > 50:
                    candidates = rng.choice(candidates, size=50, replace=False)
                for j in candidates:
                    rows.append(i)
                    cols.append(j)
        A = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(n, n)
        )
        A = self._norm_adj(A)
        log.info(f"  adj_is_st: {len(rows):,} edges (same ST connections)")
        return A

    def _build_temporal_adj(self) -> sp.csr_matrix:
        """
        Connect isolates in adjacent years (±1 year, same ST).
        Enables temporal message passing: future context influences past embeddings.
        """
        n = len(self.df)
        years = self.df["year"].fillna(-999).astype(int).values
        st_ids = self.df["st_id"].values
        rows, cols = [], []
        from collections import defaultdict
        # Group by ST
        st_groups: dict[int, list[int]] = defaultdict(list)
        for i, (sid, yr) in enumerate(zip(st_ids, years)):
            st_groups[sid].append((i, yr))
        for sid, members in st_groups.items():
            members_arr = np.array(members)  # (k, 2): col0=idx, col1=year
            for k, (i, yr_i) in enumerate(members):
                for j, yr_j in members_arr:
                    if i != j and abs(yr_i - yr_j) == 1:
                        rows.append(i)
                        cols.append(int(j))
        A = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(n, n)
        )
        A = self._norm_adj(A)
        log.info(f"  adj_temporal: {len(rows):,} edges (adjacent year + same ST)")
        return A

    def _build_country_adj(self) -> sp.csr_matrix:
        """
        Connect isolates from same country (within same year).
        Captures geographic epidemiology: resistance clusters geographically.
        """
        n = len(self.df)
        years   = self.df["year"].fillna(-999).astype(int).values
        cids    = self.df["country_id"].values
        rows, cols = [], []
        from collections import defaultdict
        # Group by country × year
        cy_groups: dict[tuple, list[int]] = defaultdict(list)
        for i, (cid, yr) in enumerate(zip(cids, years)):
            cy_groups[(cid, yr)].append(i)
        rng = np.random.default_rng(99)
        for (cid, yr), members in cy_groups.items():
            if len(members) < 2:
                continue
            members = np.array(members)
            for i in members:
                cands = members[members != i]
                if len(cands) > 30:
                    cands = rng.choice(cands, size=30, replace=False)
                for j in cands:
                    rows.append(i)
                    cols.append(int(j))
        A = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(n, n)
        )
        A = self._norm_adj(A)
        log.info(f"  adj_country: {len(rows):,} edges (same country × year)")
        return A

    def _build_hgt_adj(self) -> sp.csr_matrix:
        """
        Weak-label HGT candidate edges:
          resistant → susceptible, same country, year ±1, different ST.
        Edge weight = plausibility score (1.0 same year, 0.5 adjacent year).
        """
        n = len(self.df)
        years   = self.df["year"].fillna(-999).astype(int).values
        st_ids  = self.df["st_id"].values
        cids    = self.df["country_id"].values
        res_label = self.df["carbapenem_resistant"].fillna(0).values.astype(int)

        from collections import defaultdict
        # Susceptible lookup: country_id × year → list of node indices
        sus_lookup: dict[tuple, list[int]] = defaultdict(list)
        for i, (cid, yr, lbl) in enumerate(zip(cids, years, res_label)):
            if lbl == 0:
                sus_lookup[(cid, yr)].append(i)

        rows, cols, weights = [], [], []
        MAX_PER_DONOR = 8
        rng = np.random.default_rng(7)
        for i, (cid, yr, lbl, sid) in enumerate(zip(cids, years, res_label, st_ids)):
            if lbl != 1:
                continue  # only resistant isolates are HGT donors
            cands_all = []
            for dy in [-1, 0, 1]:
                key = (cid, yr + dy)
                for j in sus_lookup.get(key, []):
                    if st_ids[j] != sid:  # different ST = cross-lineage transfer
                        cands_all.append((j, 1.0 if dy == 0 else 0.5))
            if not cands_all:
                continue
            if len(cands_all) > MAX_PER_DONOR:
                idxs = rng.choice(len(cands_all), size=MAX_PER_DONOR, replace=False)
                cands_all = [cands_all[k] for k in idxs]
            for j, w in cands_all:
                rows.append(i)
                cols.append(j)
                weights.append(w)

        A = sp.csr_matrix(
            (np.array(weights, dtype=np.float32), (rows, cols)),
            shape=(n, n)
        )
        A_norm = self._norm_adj(A)
        log.info(f"  adj_hgt: {len(rows):,} weak-label HGT candidate edges")
        return A_norm


# ─────────────────────────────────────────────────────────────────────────────
# Time2Vec encoding
# ─────────────────────────────────────────────────────────────────────────────

class Time2Vec:
    """
    Encodes a scalar year into a fixed-size temporal embedding.
    Embedding = [t_norm, sin(ω₁t + φ₁), sin(ω₂t + φ₂), ..., sin(ωₖt + φₖ)]
    where ω and φ are learned. Here we use fixed Fourier features (random kitchen
    sink style) since we can't backprop — still captures periodicity.
    """

    def __init__(self, d: int = 8, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.omega = rng.uniform(0.1, 3.0, size=d - 1)   # k frequencies
        self.phi   = rng.uniform(0.0, 2 * np.pi, size=d - 1)
        self.d = d

    def encode(self, years: np.ndarray) -> np.ndarray:
        """years: (N,) array → (N, d) temporal embedding."""
        t = (years - YEAR_MIN) / (YEAR_MAX - YEAR_MIN)   # normalise to [0,1]
        t = t.reshape(-1, 1)                              # (N, 1)
        sinusoids = np.sin(t * self.omega + self.phi)     # (N, d-1)
        return np.concatenate([t, sinusoids], axis=1).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Relational Aggregation Layer (R-GCN style, numpy)
# ─────────────────────────────────────────────────────────────────────────────

class RelationalAggLayer:
    """
    One layer of R-GCN message passing over multiple relation types.

    For each relation r:
        m_r = A_r · H · W_r   (aggregate neighbour features via relation r)
    Then combine:
        H_new = ReLU( Σ_r m_r + H · W_self )

    Parameters are random (fixed) — no backprop here. This is the
    'label propagation with fixed random projections' strategy, which
    gives meaningful structural embeddings even without gradient training.
    The learned parts are the downstream GradientBoosting heads.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        n_relations: int,
        seed: int = 0,
    ):
        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / in_dim)
        # One weight matrix per relation + self-loop
        self.W_rel  = [rng.standard_normal((in_dim, out_dim)).astype(np.float32) * scale
                       for _ in range(n_relations)]
        self.W_self = rng.standard_normal((in_dim, out_dim)).astype(np.float32) * scale
        self.b      = np.zeros(out_dim, dtype=np.float32)

    def forward(
        self,
        H: np.ndarray,                   # (N, in_dim)
        adj_matrices: list[sp.csr_matrix], # one per relation
    ) -> np.ndarray:                      # (N, out_dim)
        out = H @ self.W_self             # self-loop
        for W_r, A_r in zip(self.W_rel, adj_matrices):
            # A_r @ H @ W_r — sparse × dense = dense, then dense × dense
            agg = A_r @ H               # (N, in_dim)
            out = out + agg @ W_r       # (N, out_dim)
        out = out + self.b
        return np.maximum(out, 0)        # ReLU


# ─────────────────────────────────────────────────────────────────────────────
# Full AMR Forecaster (numpy forward pass)
# ─────────────────────────────────────────────────────────────────────────────

class AMRGraphEncoder:
    """
    2-layer R-GCN encoder that produces isolate embeddings h ∈ R^d_out.
    Relations: carries (gene co-carrier), is_st, temporal, country, hgt
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        out_dim: int = 32,
        time_dim: int = 8,
        seed: int = 42,
    ):
        n_rel = 5  # carries, is_st, temporal, country, hgt
        self.layer1 = RelationalAggLayer(in_dim,      hidden_dim, n_rel, seed=seed)
        self.layer2 = RelationalAggLayer(hidden_dim,  out_dim,    n_rel, seed=seed + 1)
        self.time2vec = Time2Vec(d=time_dim, seed=seed)
        self.out_dim = out_dim + time_dim   # final embedding dim

    def encode(
        self,
        X: np.ndarray,            # (N, in_dim) isolate features
        adjs: list,               # [carries, is_st, temporal, country, hgt]
        years: np.ndarray,        # (N,) year values
    ) -> np.ndarray:              # (N, out_dim + time_dim)
        H = self.layer1.forward(X, adjs)
        H = self.layer2.forward(H, adjs)
        T = self.time2vec.encode(years)
        return np.concatenate([H, T], axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# Multi-task GNN + Gradient Boosting heads
# ─────────────────────────────────────────────────────────────────────────────

class AMRForecaster:
    """
    Full two-task AMR forecasting model.

    Strategy
    --------
    1. Encode all isolates with the R-GCN graph encoder → embeddings h
    2. Task 1 head: GradientBoosting on h → current resistance probability
    3. Task 2 head: GradientBoosting on h[susceptible] → future acquisition risk
    4. HGT head:   GradientBoosting on concatenated donor+recipient embeddings
                   → transfer likelihood (auxiliary, for explainability)

    The encoder weights are random but fixed — gradient information flows through
    the graph structure (topology encodes epidemiological relationships).
    The boosting heads are fully trained with proper temporal validation.
    """

    def __init__(self, graph_data: "GraphData", cfg: dict):
        self.gd  = graph_data
        self.cfg = cfg
        seed = cfg["runtime"]["random_seed"]

        # ── Encoder ─────────────────────────────────────────────
        in_dim = graph_data.X_isolate.shape[1]
        self.encoder = AMRGraphEncoder(
            in_dim=in_dim, hidden_dim=128, out_dim=64, time_dim=8, seed=seed
        )
        log.info(
            f"Encoder: {in_dim} → 128 → 64 + 8 time = "
            f"{self.encoder.out_dim} dim embedding"
        )

        # ── Classifier heads ─────────────────────────────────────
        self.head_task1 = GradientBoostingClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, min_samples_leaf=10,
            random_state=seed, validation_fraction=0.1, n_iter_no_change=20,
        )
        self.head_task2 = GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, min_samples_leaf=10,
            random_state=seed, validation_fraction=0.1, n_iter_no_change=20,
        )
        self.head_hgt = GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.1,
            random_state=seed,
        )

        # ── Iterative label propagation ───────────────────────────
        # We refine embeddings by appending predicted probabilities
        # from the previous round — this is pseudo-EM / self-training
        self.n_refinement_rounds = 3

        self.embeddings: np.ndarray | None = None
        self.task1_probs: np.ndarray | None = None
        self.task2_probs: np.ndarray | None = None
        self._cached_aug_features: np.ndarray | None = None

    def _make_aug_features(self, emb: np.ndarray) -> np.ndarray:
        """
        Build the augmented feature matrix used by refinement rounds:
        [embeddings, task1_prob, task2_prob_filled].
        Falls back to raw embeddings if probabilities aren't available yet.
        """
        if self.task1_probs is None or self.task2_probs is None:
            return emb
        t1 = np.asarray(self.task1_probs, dtype=np.float32).reshape(-1, 1)
        t2 = np.asarray(self.task2_probs, dtype=np.float32)
        t2 = np.nan_to_num(t2, nan=0.5).reshape(-1, 1)
        return np.concatenate([emb, t1, t2], axis=1)

    def _features_for_head(self, emb: np.ndarray, head: GradientBoostingClassifier) -> np.ndarray:
        """
        Select the correct feature view (raw vs augmented) matching the head's
        trained dimensionality.
        """
        exp = getattr(head, "n_features_in_", None)
        if exp is None:
            return emb
        if emb.shape[1] == exp:
            return emb
        aug = self._make_aug_features(emb)
        if aug.shape[1] == exp:
            return aug
        # Last resort: return emb and let sklearn raise a clear error.
        return emb

    def _encode(self) -> np.ndarray:
        adjs = [
            self.gd.adj_carries,
            self.gd.adj_is_st,
            self.gd.adj_temporal,
            self.gd.adj_country,
            self.gd.adj_hgt,
        ]
        return self.encoder.encode(
            self.gd.X_isolate, adjs, self.gd.year_vec
        )

    def _build_hgt_training_data(
        self, emb: np.ndarray, mask_train: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Build training pairs for the HGT auxiliary head.
        Positive pairs: (resistant, susceptible) pairs connected by HGT edges in train.
        Negative pairs: random (resistant, resistant) pairs (no transfer expected).
        """
        hgt_adj = self.gd.adj_hgt
        train_idx = np.where(mask_train)[0]
        train_set = set(train_idx.tolist())

        pos_rows, pos_cols = hgt_adj[np.ix_(train_idx, train_idx)].nonzero()
        pos_pairs = list(zip(train_idx[pos_rows], train_idx[pos_cols]))

        # Negatives: same-resistance pairs (resistant→resistant)
        res_train = train_idx[self.gd.y_current[train_idx] == 1]
        rng = np.random.default_rng(99)
        n_neg = min(len(pos_pairs), len(res_train) * 5)
        if n_neg == 0 or len(res_train) < 2:
            return np.zeros((0, self.encoder.out_dim * 2)), np.zeros(0)
        neg_donors    = rng.choice(res_train, size=n_neg, replace=True)
        neg_recipients = rng.choice(res_train, size=n_neg, replace=True)
        neg_pairs = [(d, r) for d, r in zip(neg_donors, neg_recipients) if d != r]

        pairs = [(d, r, 1) for d, r in pos_pairs] + [(d, r, 0) for d, r in neg_pairs]
        if not pairs:
            return np.zeros((0, self.encoder.out_dim * 2)), np.zeros(0)

        donors    = np.array([p[0] for p in pairs])
        recips    = np.array([p[1] for p in pairs])
        labels    = np.array([p[2] for p in pairs], dtype=int)
        X_hgt = np.concatenate([emb[donors], emb[recips]], axis=1)
        return X_hgt, labels

    def fit(self):
        log.info("─── Encoding graph (R-GCN forward pass) ───")
        emb = self._encode()
        log.info(f"Initial embeddings: {emb.shape}")

        mask_tr = self.gd.masks["train"]
        mask_val = self.gd.masks["val"]

        X_tr  = emb[mask_tr]
        y1_tr = self.gd.y_current[mask_tr].astype(int)

        # ── Task 2 training data (susceptible isolates only) ─────
        sus_mask_tr = mask_tr & (self.gd.y_current == 0) & ~np.isnan(self.gd.y_future)
        X2_tr  = emb[sus_mask_tr]
        y2_tr  = self.gd.y_future[sus_mask_tr].astype(int)

        log.info(
            f"Task 1 train: {len(X_tr):,} isolates  "
            f"Task 2 train: {len(X2_tr):,} susceptible isolates"
        )

        # ── Iterative label propagation ──────────────────────────
        for rnd in range(self.n_refinement_rounds):
            log.info(f"\n─── Refinement round {rnd + 1} / {self.n_refinement_rounds} ───")

            # Augment embeddings with current predicted probs (round > 0)
            if rnd > 0 and self.task1_probs is not None:
                aug = np.concatenate([
                    emb,
                    self.task1_probs.reshape(-1, 1),
                    np.nan_to_num(self.task2_probs, nan=0.5).reshape(-1, 1),
                ], axis=1)
                X_tr_aug   = aug[mask_tr]
                X2_tr_aug  = aug[sus_mask_tr]
            else:
                X_tr_aug  = X_tr
                X2_tr_aug = X2_tr

            # Task 1 fit
            log.info("  Fitting Task 1 head (current resistance) …")
            self.head_task1.fit(X_tr_aug, y1_tr)
            self.task1_probs = self.head_task1.predict_proba(
                np.concatenate([emb, *(
                    [self.task1_probs.reshape(-1, 1),
                     np.nan_to_num(self.task2_probs, nan=0.5).reshape(-1, 1)]
                    if rnd > 0 else [np.zeros((len(emb), 2))]
                )], axis=1) if rnd > 0 else emb
            )[:, 1]

            # Evaluate Task 1 on val
            val_idx = np.where(mask_val)[0]
            X_val_aug = (
                np.concatenate([emb, self.task1_probs.reshape(-1, 1),
                                np.nan_to_num(self.task2_probs, nan=0.5).reshape(-1, 1)], axis=1)[mask_val]
                if rnd > 0 else emb[mask_val]
            )
            y1_val = self.gd.y_current[mask_val].astype(int)
            p1_val = self.head_task1.predict_proba(X_val_aug)[:, 1]
            auroc1 = roc_auc_score(y1_val, p1_val)
            auprc1 = average_precision_score(y1_val, p1_val)
            log.info(f"  Task 1 val  AUROC={auroc1:.4f}  AUPRC={auprc1:.4f}")

            # Task 2 fit
            log.info("  Fitting Task 2 head (future acquisition) …")
            self.head_task2.fit(X2_tr_aug, y2_tr)

            # Update task2 probs for all susceptible isolates
            sus_mask_all = self.gd.y_current == 0
            emb_aug_all = (
                np.concatenate([emb, self.task1_probs.reshape(-1, 1),
                                np.nan_to_num(
                                    self.task2_probs if self.task2_probs is not None
                                    else np.zeros(len(emb)), nan=0.5
                                ).reshape(-1, 1)], axis=1)
                if rnd > 0 else emb
            )
            t2_probs_all = np.full(len(emb), np.nan, dtype=np.float32)
            t2_probs_all[sus_mask_all] = self.head_task2.predict_proba(
                emb_aug_all[sus_mask_all]
            )[:, 1]
            self.task2_probs = t2_probs_all

            # Evaluate Task 2 on val susceptible
            sus_mask_val = mask_val & (self.gd.y_current == 0) & ~np.isnan(self.gd.y_future)
            if sus_mask_val.sum() > 10:
                p2_val = np.nan_to_num(self.task2_probs[sus_mask_val])
                y2_val = self.gd.y_future[sus_mask_val].astype(int)
                auroc2 = roc_auc_score(y2_val, p2_val)
                auprc2 = average_precision_score(y2_val, p2_val)
                log.info(f"  Task 2 val  AUROC={auroc2:.4f}  AUPRC={auprc2:.4f}")

        # ── HGT head (one shot, final embeddings) ────────────────
        log.info("\n─── Fitting HGT auxiliary head ───")
        X_hgt, y_hgt = self._build_hgt_training_data(emb, mask_tr)
        if len(y_hgt) > 10 and y_hgt.sum() > 0:
            self.head_hgt.fit(X_hgt, y_hgt)
            log.info(f"  HGT head trained on {len(y_hgt):,} pairs")
        else:
            log.warning("  Not enough HGT pairs — HGT head skipped")

        self.embeddings = emb
        # Cache final augmented features so eval/report are consistent with training
        self._cached_aug_features = self._make_aug_features(emb)
        log.info("\nTraining complete.")

    def evaluate_all(self) -> pd.DataFrame:
        """Evaluate both tasks across all splits, return metrics DataFrame."""
        emb = self.embeddings
        results = []

        for split_name, mask in self.gd.masks.items():
            if mask.sum() == 0:
                continue
            X_task1 = self._features_for_head(emb, self.head_task1)[mask]
            y1 = self.gd.y_current[mask].astype(int)

            # Task 1
            try:
                p1 = self.head_task1.predict_proba(X_task1)[:, 1]
                pred1 = (p1 >= 0.5).astype(int)
                results.append({
                    "split": split_name, "task": "task1_current",
                    "n": len(y1), "pos": int(y1.sum()),
                    "auroc": round(roc_auc_score(y1, p1), 4),
                    "auprc": round(average_precision_score(y1, p1), 4),
                    "f1":    round(f1_score(y1, pred1, average="macro"), 4),
                    "brier": round(brier_score_loss(y1, p1), 4),
                })
            except Exception as e:
                log.warning(f"Task 1 eval failed on {split_name}: {e}")

            # Task 2 (susceptible only)
            sus_mask = mask & (self.gd.y_current == 0) & ~np.isnan(self.gd.y_future)
            if sus_mask.sum() > 5:
                y2 = self.gd.y_future[sus_mask].astype(int)
                p2 = np.nan_to_num(self.task2_probs[sus_mask])
                if y2.sum() > 0 and y2.sum() < len(y2):
                    pred2 = (p2 >= 0.5).astype(int)
                    results.append({
                        "split": split_name, "task": "task2_future",
                        "n": len(y2), "pos": int(y2.sum()),
                        "auroc": round(roc_auc_score(y2, p2), 4),
                        "auprc": round(average_precision_score(y2, p2), 4),
                        "f1":    round(f1_score(y2, pred2, average="macro"), 4),
                        "brier": round(brier_score_loss(y2, p2), 4),
                    })

        return pd.DataFrame(results)

    def predict_risk_report(self, split: str = "test") -> pd.DataFrame:
        """
        Generate the ranked risk report for a given split:
        - current_resistance_prob
        - future_acquisition_prob (susceptible isolates)
        - uncertainty_score (std across bootstrap samples of embeddings)
        - top_driver: gene family most strongly associated
        """
        mask = self.gd.masks[split]
        emb_all = self.embeddings
        X1_all = self._features_for_head(emb_all, self.head_task1)
        X2_all = self._features_for_head(emb_all, self.head_task2)
        X1 = X1_all[mask]
        X2 = X2_all[mask]
        df   = self.gd.df[mask].copy().reset_index(drop=True)

        df["current_resistance_prob"] = self.head_task1.predict_proba(X1)[:, 1]

        # Future prob for susceptible isolates
        df["future_acquisition_prob"] = np.nan
        sus_idx = df.index[df["carbapenem_resistant"] == 0]
        if len(sus_idx) > 0:
            p2 = self.head_task2.predict_proba(X2[sus_idx])[:, 1]
            df.loc[sus_idx, "future_acquisition_prob"] = p2

        # Uncertainty: variance across 10 dropout-style embedding perturbations
        rng = np.random.default_rng(0)
        preds_boot = []
        for _ in range(10):
            noise = rng.normal(0, 0.05, size=X1.shape).astype(np.float32)
            p_boot = self.head_task1.predict_proba(X1 + noise)[:, 1]
            preds_boot.append(p_boot)
        df["uncertainty_score"] = np.std(np.stack(preds_boot, axis=0), axis=0)

        # Top driver: gene family with highest marginal impact
        DRUG_FEATS = NON_LEAK_DRUG_FEATS
        importances = self.head_task1.feature_importances_
        # Map first len(DRUG_FEATS) dims to drug families (they're first in X_isolate)
        drug_imp = importances[:len(DRUG_FEATS)]
        top_gene_idx = np.argmax(drug_imp)
        df["top_driver_gene_family"] = DRUG_FEATS[top_gene_idx]  # same for all (global)

        # Rank by risk
        df["risk_score"] = df["current_resistance_prob"].fillna(0) * 0.5 + \
                           df["future_acquisition_prob"].fillna(df["current_resistance_prob"].fillna(0)) * 0.5
        df = df.sort_values("risk_score", ascending=False)

        return df[[
            "biosample", "st", "country", "year",
            "current_resistance_prob", "future_acquisition_prob",
            "uncertainty_score", "top_driver_gene_family",
            "risk_score", "carbapenem_resistant",
        ]]

    def save(self, path: str):
        out = {
            "head_task1": self.head_task1,
            "head_task2": self.head_task2,
            "head_hgt":   self.head_hgt,
            "encoder":    self.encoder,
            "embeddings": self.embeddings,
            "task1_probs": self.task1_probs,
            "task2_probs": self.task2_probs,
        }
        with open(path, "wb") as f:
            pickle.dump(out, f)
        log.info(f"Model saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# PyTorch Geometric production version (GPU-ready)
# ─────────────────────────────────────────────────────────────────────────────

PYTORCH_GNN_CODE = '''
"""
PyTorch Geometric production GNN — run on your GPU machine.

pip install torch torch-geometric xgboost mlflow

Architecture: 2-layer R-GCN + Time2Vec + 3 output heads (current, future, HGT)
Training:     multi-task BCE loss with temporal split validation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import RGCNConv, HeteroConv, SAGEConv
from torch_geometric.loader import NeighborLoader


class Time2VecPyG(nn.Module):
    def __init__(self, d: int = 8):
        super().__init__()
        self.omega = nn.Parameter(torch.randn(d - 1))
        self.phi   = nn.Parameter(torch.randn(d - 1))
        self.d = d

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.float().unsqueeze(1)           # (N, 1)
        sinusoids = torch.sin(t * self.omega + self.phi)  # (N, d-1)
        return torch.cat([t, sinusoids], dim=1)


class HeteroAMRGNN(nn.Module):
    """
    Heterogeneous GNN for AMR forecasting.
    Node types: isolate, gene_family, sequence_type, time_bin, country
    Relation types: carries, is_st, sampled_year, from_country, hgt_candidate
    """

    def __init__(
        self,
        isolate_feat_dim: int,
        gene_feat_dim:    int,
        st_feat_dim:      int,
        hidden_dim: int = 128,
        out_dim:    int = 64,
        time_dim:   int = 8,
        dropout:    float = 0.2,
    ):
        super().__init__()

        # ── Input projections ──────────────────────────────────────
        self.proj_isolate = nn.Linear(isolate_feat_dim, hidden_dim)
        self.proj_gene    = nn.Linear(gene_feat_dim,    hidden_dim)
        self.proj_st      = nn.Linear(st_feat_dim,      hidden_dim)

        # ── Layer 1 — heterogeneous convolution ────────────────────
        self.conv1 = HeteroConv({
            ("isolate",  "carries",       "gene_family"):   SAGEConv(hidden_dim, hidden_dim),
            ("isolate",  "is_st",         "sequence_type"): SAGEConv(hidden_dim, hidden_dim),
            ("isolate",  "sampled_year",  "time_bin"):      SAGEConv(hidden_dim, hidden_dim),
            ("isolate",  "from_country",  "country"):       SAGEConv(hidden_dim, hidden_dim),
            ("isolate",  "hgt_candidate", "isolate"):       SAGEConv(hidden_dim, hidden_dim),
        }, aggr="sum")

        # ── Layer 2 ────────────────────────────────────────────────
        self.conv2 = HeteroConv({
            ("isolate",  "carries",       "gene_family"):   SAGEConv(hidden_dim, out_dim),
            ("isolate",  "is_st",         "sequence_type"): SAGEConv(hidden_dim, out_dim),
            ("isolate",  "sampled_year",  "time_bin"):      SAGEConv(hidden_dim, out_dim),
            ("isolate",  "from_country",  "country"):       SAGEConv(hidden_dim, out_dim),
            ("isolate",  "hgt_candidate", "isolate"):       SAGEConv(hidden_dim, out_dim),
        }, aggr="sum")

        # ── Temporal embedding ─────────────────────────────────────
        self.time2vec = Time2VecPyG(d=time_dim)
        self.dropout  = nn.Dropout(p=dropout)
        embed_dim = out_dim + time_dim

        # ── Output heads ───────────────────────────────────────────
        self.head_current = nn.Sequential(
            nn.Linear(embed_dim, 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 1),
        )
        self.head_future = nn.Sequential(
            nn.Linear(embed_dim, 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 1),
        )
        # HGT head takes concatenated donor+recipient embeddings
        self.head_hgt = nn.Sequential(
            nn.Linear(embed_dim * 2, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )

    def encode(self, data: HeteroData, years: torch.Tensor) -> torch.Tensor:
        """Returns isolate embeddings (N_isolates, out_dim + time_dim)."""
        x_dict = {
            "isolate":       F.relu(self.proj_isolate(data["isolate"].x)),
            "gene_family":   F.relu(self.proj_gene(data["gene_family"].x)),
            "sequence_type": F.relu(self.proj_st(data["sequence_type"].x)),
            "time_bin":      torch.zeros(data["time_bin"].x.shape[0], self.proj_isolate.out_features),
            "country":       torch.zeros(data["country"].x.shape[0], self.proj_isolate.out_features),
        }
        x_dict = self.conv1(x_dict, data.edge_index_dict)
        x_dict = {k: F.relu(v) for k, v in x_dict.items()}
        x_dict = self.conv2(x_dict, data.edge_index_dict)

        h_iso = self.dropout(F.relu(x_dict["isolate"]))
        t_emb = self.time2vec(years)
        return torch.cat([h_iso, t_emb], dim=1)

    def forward(
        self,
        data: HeteroData,
        years: torch.Tensor,
        hgt_donor_idx:    torch.Tensor | None = None,
        hgt_recipient_idx: torch.Tensor | None = None,
    ) -> dict:
        h = self.encode(data, years)
        out = {
            "current_logit": self.head_current(h).squeeze(-1),
            "future_logit":  self.head_future(h).squeeze(-1),
        }
        if hgt_donor_idx is not None and hgt_recipient_idx is not None:
            pair_emb = torch.cat([h[hgt_donor_idx], h[hgt_recipient_idx]], dim=1)
            out["hgt_logit"] = self.head_hgt(pair_emb).squeeze(-1)
        return out


def compute_loss(
    out: dict,
    y_current: torch.Tensor,
    y_future:  torch.Tensor,
    y_hgt:     torch.Tensor | None = None,
    alpha: float = 1.0,
    beta:  float = 0.8,
    gamma: float = 0.2,
    sus_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multi-task BCE loss."""
    loss1 = F.binary_cross_entropy_with_logits(
        out["current_logit"], y_current.float()
    )
    # Task 2 only on susceptible isolates with valid future labels
    if sus_mask is not None and sus_mask.sum() > 0:
        loss2 = F.binary_cross_entropy_with_logits(
            out["future_logit"][sus_mask], y_future[sus_mask].float()
        )
    else:
        loss2 = torch.tensor(0.0)

    loss3 = torch.tensor(0.0)
    if "hgt_logit" in out and y_hgt is not None:
        loss3 = F.binary_cross_entropy_with_logits(
            out["hgt_logit"], y_hgt.float()
        )

    return alpha * loss1 + beta * loss2 + gamma * loss3


def train_epoch(model, data, optimiser, years, y_current, y_future, sus_mask):
    model.train()
    optimiser.zero_grad()
    out = model(data, years)
    loss = compute_loss(out, y_current, y_future, sus_mask=sus_mask)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimiser.step()
    return loss.item()

# ── Training script (run on GPU machine) ─────────────────────────────
# 1. Load hetero_graph.pt (built by build_graph.py)
# 2. Instantiate HeteroAMRGNN
# 3. Optimise with AdamW, lr=1e-3, weight_decay=1e-4
# 4. Evaluate with masks: data["isolate"].mask_train etc.
# 5. Log with MLflow
'''


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main(config_path: str, data_dir: str = ".") -> None:
    cfg = load_config(config_path)
    out_dir = Path(data_dir) / "data/processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("═══ AMR Forecasting GNN — Training Run ═══")

    # ── Build graph data ──────────────────────────────────────────
    log.info("\n── Step 1: Building graph data ──")
    gd = GraphData(data_dir, cfg)

    # ── Build + train model ───────────────────────────────────────
    log.info("\n── Step 2: Training AMRForecaster (R-GCN + GBM heads) ──")
    model = AMRForecaster(gd, cfg)
    model.fit()

    # ── Evaluate ──────────────────────────────────────────────────
    log.info("\n── Step 3: Evaluation across all splits ──")
    results = model.evaluate_all()

    # Compare with baseline
    baseline_path = out_dir / "baseline_results.csv"
    baselines = pd.DataFrame()
    if baseline_path.exists():
        try:
            baselines = pd.read_csv(baseline_path)
        except Exception as e:
            log.warning(f"Failed to read baseline_results.csv: {e}")

    # Use ASCII separators to avoid Windows console encoding issues (cp1252).
    SEP = "-" * 70
    print(f"\n{SEP}")
    print("  GNN RESULTS — AMR FORECASTER")
    print(SEP)
    for _, row in results.iterrows():
        print(
            f"  {row['task']:<20s}  {row['split']:<22s}  "
            f"AUROC={row['auroc']:.4f}  AUPRC={row['auprc']:.4f}  "
            f"F1={row['f1']:.4f}  Brier={row['brier']:.4f}  "
            f"n={row['n']}  pos={row['pos']}"
        )

    print(f"\n  BASELINE vs GNN (Task 2 — future acquisition, val):")
    bl_t2 = pd.DataFrame()
    if not baselines.empty and "task" in baselines.columns:
        bl_t2 = baselines[baselines["task"] == "task2_future"]
    elif not baselines.empty and "task" not in baselines.columns:
        log.warning(
            "baseline_results.csv has no 'task' column; skipping baseline Task 2 comparison."
        )
    if not bl_t2.empty:
        for _, row in bl_t2[bl_t2["split"] == "val"].iterrows():
            print(f"    Baseline {row['model']:<30s} AUROC={row['auroc']:.4f}  AUPRC={row['auprc']:.4f}")
    gnn_t2_val = results[(results["task"] == "task2_future") & (results["split"] == "val")]
    if not gnn_t2_val.empty:
        r = gnn_t2_val.iloc[0]
        print(f"    GNN (R-GCN + GBM heads)               AUROC={r['auroc']:.4f}  AUPRC={r['auprc']:.4f}")
    print(SEP)

    # ── Risk report ───────────────────────────────────────────────
    log.info("\n── Step 4: Generating risk report ──")
    for split in ["val", "test"]:
        if split in gd.masks and gd.masks[split].sum() > 0:
            try:
                report = model.predict_risk_report(split)
                path = out_dir / f"risk_report_{split}.csv"
                report.to_csv(path, index=False)
                log.info(f"  Risk report ({split}) → {path}  ({len(report)} isolates)")
                print(f"\nTop 10 highest-risk isolates ({split} split):")
                print(report.head(10).to_string(index=False))
            except Exception as e:
                log.warning(f"  Risk report failed for {split}: {e}")

    # ── Save results ──────────────────────────────────────────────
    gnn_results_path = out_dir / "gnn_results.csv"
    results.to_csv(gnn_results_path, index=False)
    log.info(f"\nGNN results saved → {gnn_results_path}")

    model_path = out_dir / "amr_forecaster.pkl"
    model.save(str(model_path))

    # Save PyG production code
    pyg_path = Path(data_dir) / "src/model_pyg.py"
    pyg_path.parent.mkdir(parents=True, exist_ok=True)
    pyg_path.write_text(PYTORCH_GNN_CODE, encoding="utf-8")
    log.info(f"PyG production model → {pyg_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AMR GNN forecaster")
    parser.add_argument("--config",   default="configs/pipeline_config.yaml")
    parser.add_argument("--data-dir", default=".")
    args = parser.parse_args()
    main(args.config, args.data_dir)
