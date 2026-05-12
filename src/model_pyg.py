
"""
PyTorch Geometric production GNN — run on your GPU machine.

pip install torch torch-geometric xgboost mlflow

Architecture: 2-layer R-GCN + Time2Vec + 3 output heads (current, future, HGT)
Training:     multi-task BCE loss with temporal split validation
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from torch_geometric.data import HeteroData
from torch_geometric.nn import RGCNConv, HeteroConv, SAGEConv
from torch_geometric.loader import NeighborLoader


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] model_pyg - %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("model_pyg")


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
        device = data["isolate"].x.device
        x_dict = {
            "isolate":       F.relu(self.proj_isolate(data["isolate"].x)),
            "gene_family":   F.relu(self.proj_gene(data["gene_family"].x)),
            "sequence_type": F.relu(self.proj_st(data["sequence_type"].x)),
            "time_bin":      torch.zeros(
                data["time_bin"].x.shape[0], self.proj_isolate.out_features, device=device
            ),
            "country":       torch.zeros(
                data["country"].x.shape[0], self.proj_isolate.out_features, device=device
            ),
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


def _load_hetero_graph(path: Path) -> HeteroData:
    # PyTorch 2.6 defaults to weights_only=True, which fails for HeteroData.
    return torch.load(path, map_location="cpu", weights_only=False)


def _get_mask(data: HeteroData, split: str) -> torch.Tensor:
    attr = f"mask_{split}"
    if not hasattr(data["isolate"], attr):
        raise ValueError(f"Missing split mask: isolate.{attr}")
    return getattr(data["isolate"], attr).bool()


def _repair_mask_size(
    data: HeteroData, split: str, splits_dir: Path, device: torch.device
) -> torch.Tensor:
    """
    Ensure split mask length matches number of isolate nodes.
    Priority:
      1) Existing graph mask if size matches.
      2) Rebuild from data/splits/<split>.csv using isolate biosample IDs.
      3) Fallback: truncate/pad existing mask to expected size.
    """
    n_iso = int(data["isolate"].x.shape[0])
    attr = f"mask_{split}"
    existing = None
    if hasattr(data["isolate"], attr):
        existing = getattr(data["isolate"], attr).bool().to(device)
        if int(existing.shape[0]) == n_iso:
            return existing

    if existing is not None:
        log.warning(
            f"Mask size mismatch for {split}: {int(existing.shape[0])} vs isolate nodes {n_iso}. "
            "Attempting rebuild from split CSV."
        )
    else:
        log.warning(f"Mask {attr} not found in graph. Attempting rebuild from split CSV.")

    split_csv = splits_dir / f"{split}.csv"
    if split_csv.exists() and hasattr(data["isolate"], "biosample"):
        split_df = pd.read_csv(split_csv, usecols=["biosample"])
        split_bs = set(split_df["biosample"].dropna().astype(str).tolist())
        graph_bs = [str(x) for x in data["isolate"].biosample]
        rebuilt = torch.tensor(
            [bs in split_bs for bs in graph_bs], dtype=torch.bool, device=device
        )
        setattr(data["isolate"], attr, rebuilt)
        log.info(
            f"Rebuilt mask_{split} from {split_csv} "
            f"({int(rebuilt.sum().item())} positives / {n_iso})."
        )
        return rebuilt

    # Fallback if split file or biosamples are unavailable.
    fixed = torch.zeros(n_iso, dtype=torch.bool, device=device)
    if existing is not None:
        n_copy = min(n_iso, int(existing.shape[0]))
        fixed[:n_copy] = existing[:n_copy]
    setattr(data["isolate"], attr, fixed)
    log.warning(
        f"Could not rebuild mask_{split} from splits CSV; used truncate/pad fallback "
        f"({int(fixed.sum().item())} positives / {n_iso})."
    )
    return fixed


@torch.no_grad()
def _evaluate_current(
    model: HeteroAMRGNN, data: HeteroData, years: torch.Tensor, mask: torch.Tensor
) -> dict:
    model.eval()
    out = model(data, years)
    logits = out["current_logit"][mask]
    probs = torch.sigmoid(logits)
    preds = (probs >= 0.5).long()
    y = data["isolate"].y[mask].long()
    acc = (preds == y).float().mean().item()
    # Balanced accuracy-like quick metric by class-wise recall, safe for skew.
    pos = y == 1
    neg = y == 0
    tpr = ((preds[pos] == 1).float().mean().item()) if pos.any() else 0.0
    tnr = ((preds[neg] == 0).float().mean().item()) if neg.any() else 0.0
    bal_acc = 0.5 * (tpr + tnr)

    y_np = y.detach().cpu().numpy()
    p_np = probs.detach().cpu().numpy()

    auroc = float("nan")
    auprc = float("nan")
    if len(np.unique(y_np)) == 2:
        auroc = float(roc_auc_score(y_np, p_np))
        auprc = float(average_precision_score(y_np, p_np))

    return {
        "acc": acc,
        "bal_acc": bal_acc,
        "pos_rate": float(preds.float().mean().item()),
        "prob_mean": float(probs.mean().item()),
        "prob_std": float(probs.std(unbiased=False).item()),
        "logit_mean": float(logits.mean().item()),
        "logit_std": float(logits.std(unbiased=False).item()),
        "auroc": auroc,
        "auprc": auprc,
    }


@torch.no_grad()
def _predict_current_probs(
    model: HeteroAMRGNN, data: HeteroData, years: torch.Tensor, mask: torch.Tensor
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    out = model(data, years)
    probs = torch.sigmoid(out["current_logit"][mask]).detach().cpu().numpy()
    y = data["isolate"].y[mask].long().detach().cpu().numpy()
    return y, probs


@torch.no_grad()
def _predict_future_probs(
    model: HeteroAMRGNN, data: HeteroData, years: torch.Tensor, mask: torch.Tensor
) -> np.ndarray:
    model.eval()
    out = model(data, years)
    probs = torch.sigmoid(out["future_logit"][mask]).detach().cpu().numpy()
    return probs


def _balanced_acc_from_preds(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    tpr = float((y_pred[pos] == 1).mean()) if pos.any() else 0.0
    tnr = float((y_pred[neg] == 0).mean()) if neg.any() else 0.0
    return 0.5 * (tpr + tnr)


def _tune_threshold(y_true: np.ndarray, probs: np.ndarray) -> dict:
    thresholds = np.linspace(0.05, 0.95, 19)
    best = {"threshold": 0.5, "f1": -1.0, "bal_acc": 0.0, "pos_rate": 0.0}
    for t in thresholds:
        pred = (probs >= t).astype(int)
        f1 = f1_score(y_true, pred, average="macro")
        bal_acc = _balanced_acc_from_preds(y_true, pred)
        pos_rate = float(pred.mean())
        if f1 > best["f1"]:
            best = {
                "threshold": float(t),
                "f1": float(f1),
                "bal_acc": float(bal_acc),
                "pos_rate": pos_rate,
            }
    return best


def _evaluate_split_probs(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    out = {
        "n": int(len(y_true)),
        "pos": int(y_true.sum()),
        "f1": float(f1_score(y_true, preds, average="macro")),
        "brier": float(brier_score_loss(y_true, probs)),
    }
    if len(np.unique(y_true)) == 2:
        out["auroc"] = float(roc_auc_score(y_true, probs))
        out["auprc"] = float(average_precision_score(y_true, probs))
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")
    return out


def _build_future_labels_from_merged(
    merged: pd.DataFrame,
    biosamples: list[str],
    horizon: int = 2,
    use_country: bool = False,
) -> np.ndarray:
    """
    Build Task-2 labels (future acquisition) for isolates, matching the logic in
    `train_gnn.py::GraphData._build_future_labels()` as closely as possible.

    Note: `train_gnn.py` docstring mentions country, but its actual implementation
    uses only (st, year). Set use_country=True to enforce (st, country, year).
    """
    required = {"biosample", "st", "year", "carbapenem_resistant"}
    if use_country:
        required.add("country")
    missing = required.difference(set(merged.columns))
    if missing:
        raise ValueError(f"merged table missing required columns for Task2: {sorted(missing)}")

    m = merged.copy()
    m["biosample"] = m["biosample"].astype(str)
    m["st"] = m["st"].astype(str)
    m["year"] = pd.to_numeric(m["year"], errors="coerce")
    if use_country:
        m["country"] = m["country"].astype(str)

    # If duplicates exist, keep the first row per biosample (consistent, deterministic).
    m = m.drop_duplicates("biosample", keep="first")
    m = m.set_index("biosample", drop=False)

    # Resistant lookup
    res = m[m["carbapenem_resistant"] == 1].dropna(subset=["st", "year"])
    if use_country:
        res_keys = set(zip(res["st"], res["country"], res["year"].astype(int)))
    else:
        res_keys = set(zip(res["st"], res["year"].astype(int)))

    y_future = np.full(len(biosamples), np.nan, dtype=np.float32)
    for i, bs in enumerate(biosamples):
        row = m.loc[bs] if bs in m.index else None
        if row is None:
            continue
        if int(row["carbapenem_resistant"]) == 1:
            continue  # resistant isolates not targets for Task2
        st = str(row["st"])
        if pd.isna(row["year"]):
            continue
        yr = int(row["year"])
        if use_country:
            country = str(row["country"])
        lbl = 0.0
        for dy in range(1, horizon + 1):
            if use_country:
                if (st, country, yr + dy) in res_keys:
                    lbl = 1.0
                    break
            else:
                if (st, yr + dy) in res_keys:
                    lbl = 1.0
                    break
        y_future[i] = lbl

    return y_future


def _build_future_labels_from_graph(
    biosamples: list[str],
    st_list: list[str],
    year_arr: np.ndarray,
    y_current_arr: np.ndarray,
    horizon: int = 2,
    country_list: list[str] | None = None,
    use_country: bool = False,
) -> np.ndarray:
    """
    Build Task-2 labels directly from graph attributes (preferred).
    Mirrors `train_gnn.py::GraphData._build_future_labels()` (ST + year).
    """
    if use_country and country_list is None:
        raise ValueError("use_country=True requires country_list.")
    n = len(biosamples)
    if len(st_list) != n or len(year_arr) != n or len(y_current_arr) != n:
        raise ValueError("Graph attribute lengths do not match isolate node count.")

    # Resistant lookup
    res_mask = (y_current_arr.astype(int) == 1)
    valid_year = ~np.isnan(year_arr)
    res_idx = np.where(res_mask & valid_year)[0]
    if use_country:
        res_keys = set((st_list[i], country_list[i], int(year_arr[i])) for i in res_idx)
    else:
        res_keys = set((st_list[i], int(year_arr[i])) for i in res_idx)

    y_future = np.full(n, np.nan, dtype=np.float32)
    for i in range(n):
        if int(y_current_arr[i]) == 1:
            continue
        if np.isnan(year_arr[i]):
            continue
        st = st_list[i]
        yr = int(year_arr[i])
        lbl = 0.0
        for dy in range(1, horizon + 1):
            if use_country:
                if (st, country_list[i], yr + dy) in res_keys:
                    lbl = 1.0
                    break
            else:
                if (st, yr + dy) in res_keys:
                    lbl = 1.0
                    break
        y_future[i] = lbl
    return y_future


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyG AMR model from hetero_graph.pt")
    parser.add_argument("--graph-path", default="data/processed/graphs/hetero_graph.pt")
    parser.add_argument(
        "--merged-path",
        default="data/processed/merged_kp.csv",
        help="Merged table used to compute Task2 labels when not embedded in graph.",
    )
    parser.add_argument(
        "--future-horizon",
        type=int,
        default=2,
        help="Years ahead for Task2 future acquisition label.",
    )
    parser.add_argument(
        "--future-use-country",
        action="store_true",
        help="If set, define Task2 using (st, country, year) instead of (st, year).",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--out-dim", type=int, default=64)
    parser.add_argument("--time-dim", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-path", default="data/processed/model_pyg.pt")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument(
        "--select-metric",
        default="auprc",
        choices=["auprc", "auroc", "bal_acc"],
        help="Validation metric used for best-checkpoint selection.",
    )
    parser.add_argument(
        "--auto-pos-weight",
        action="store_true",
        help="Compute positive class weight from train split for task1 BCE.",
    )
    parser.add_argument(
        "--pos-weight",
        type=float,
        default=None,
        help="Manual positive class weight for task1 BCE. Overrides auto-pos-weight.",
    )
    parser.add_argument(
        "--results-path",
        default="data/processed/gnn_results_pyg.csv",
        help="Where to save split-wise PyG metrics CSV.",
    )
    args = parser.parse_args()

    graph_path = Path(args.graph_path)
    if not graph_path.exists():
        raise FileNotFoundError(f"Graph file not found: {graph_path}")

    log.info(f"Loading graph: {graph_path}")
    data = _load_hetero_graph(graph_path)

    required_node_types = {"isolate", "gene_family", "sequence_type", "time_bin", "country"}
    missing = required_node_types.difference(set(data.node_types))
    if missing:
        raise ValueError(f"Graph is missing node types required by model: {sorted(missing)}")

    if not hasattr(data["isolate"], "y"):
        raise ValueError("Graph isolate node store has no 'y' labels.")
    if not hasattr(data["isolate"], "year"):
        raise ValueError("Graph isolate node store has no 'year' feature.")

    device = torch.device(args.device)
    data = data.to(device)

    model = HeteroAMRGNN(
        isolate_feat_dim=data["isolate"].x.shape[1],
        gene_feat_dim=data["gene_family"].x.shape[1],
        st_feat_dim=data["sequence_type"].x.shape[1],
        hidden_dim=args.hidden_dim,
        out_dim=args.out_dim,
        time_dim=args.time_dim,
        dropout=args.dropout,
    ).to(device)

    optimiser = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    years = data["isolate"].year.float()
    y_current = data["isolate"].y.float()

    # Task-2 labels (future acquisition): prefer graph attribute, else compute from graph metadata,
    # else fall back to merged table.
    has_y_future = hasattr(data["isolate"], "y_future")
    if has_y_future:
        y_future_raw = data["isolate"].y_future.float()
        valid_future = ~torch.isnan(y_future_raw)
        y_future = torch.nan_to_num(y_future_raw, nan=0.0)
        sus_mask = (data["isolate"].y == 0) & valid_future
        log.info("Using y_future for Task 2 training.")
    else:
        y_future = torch.zeros_like(y_current)
        sus_mask = torch.zeros_like(y_current, dtype=torch.bool)
        try:
            if hasattr(data["isolate"], "biosample") and hasattr(data["isolate"], "st"):
                biosamples = [str(x) for x in data["isolate"].biosample]
                st_list = [str(x) for x in data["isolate"].st]
                year_arr = data["isolate"].year.detach().cpu().numpy().astype(float)
                ycur_arr = data["isolate"].y.detach().cpu().numpy().astype(float)
                country_list = [str(x) for x in data["isolate"].country] if hasattr(data["isolate"], "country") else None
                y_future_np = _build_future_labels_from_graph(
                    biosamples=biosamples,
                    st_list=st_list,
                    year_arr=year_arr,
                    y_current_arr=ycur_arr,
                    horizon=args.future_horizon,
                    country_list=country_list,
                    use_country=args.future_use_country,
                )
                y_future_t = torch.tensor(y_future_np, device=device)
                valid_future = ~torch.isnan(y_future_t)
                y_future = torch.nan_to_num(y_future_t, nan=0.0).float()
                sus_mask = (data["isolate"].y == 0) & valid_future
                log.info(
                    f"Computed y_future from graph attributes "
                    f"valid={int(valid_future.sum().item())} / {len(y_future_np)}"
                )
            else:
                raise ValueError("Graph is missing isolate.biosample and/or isolate.st.")
        except Exception as e_graph:
            merged_path = Path(args.merged_path)
            if merged_path.exists() and hasattr(data["isolate"], "biosample"):
                try:
                    merged = pd.read_csv(merged_path, low_memory=False)
                    biosamples = [str(x) for x in data["isolate"].biosample]
                    y_future_np = _build_future_labels_from_merged(
                        merged,
                        biosamples=biosamples,
                        horizon=args.future_horizon,
                        use_country=args.future_use_country,
                    )
                    y_future_t = torch.tensor(y_future_np, device=device)
                    valid_future = ~torch.isnan(y_future_t)
                    y_future = torch.nan_to_num(y_future_t, nan=0.0).float()
                    sus_mask = (data["isolate"].y == 0) & valid_future
                    log.info(
                        f"Computed y_future from merged table ({merged_path}) "
                        f"valid={int(valid_future.sum().item())} / {len(y_future_np)}"
                    )
                except Exception as e:
                    log.warning(f"Failed to compute Task2 labels from merged table: {e}")
                    log.warning("Task 2 loss will be skipped.")
            else:
                log.warning(f"Failed to compute Task2 labels from graph: {e_graph}")
                log.warning("No isolate.y_future in graph and merged table not found; Task 2 loss will be skipped.")

    splits_dir = Path(args.splits_dir)
    mask_train = _repair_mask_size(data, "train", splits_dir, device)
    mask_val = _repair_mask_size(data, "val", splits_dir, device)

    # Class weighting for task1 can reduce degenerate all-0/all-1 predictions.
    pos_weight = None
    if args.pos_weight is not None:
        pos_weight = torch.tensor(float(args.pos_weight), device=device)
    elif args.auto_pos_weight:
        n_pos = y_current[mask_train].sum().item()
        n_total = mask_train.sum().item()
        n_neg = max(n_total - n_pos, 1.0)
        n_pos_safe = max(n_pos, 1.0)
        pos_weight = torch.tensor(float(n_neg / n_pos_safe), device=device)
    if pos_weight is not None:
        log.info(f"Using task1 BCE pos_weight={float(pos_weight.item()):.4f}")

    best_val = -1.0
    best_state = None

    log.info(
        f"Training on {int(mask_train.sum().item())} train isolates, "
        f"validating on {int(mask_val.sum().item())} val isolates."
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimiser.zero_grad()
        out = model(data, years)

        # Restrict current-resistance supervision to train split.
        loss1 = F.binary_cross_entropy_with_logits(
            out["current_logit"][mask_train], y_current[mask_train], pos_weight=pos_weight
        )

        loss2 = torch.tensor(0.0, device=device)
        train_sus = mask_train & sus_mask
        if train_sus.any():
            loss2 = F.binary_cross_entropy_with_logits(
                out["future_logit"][train_sus], y_future[train_sus]
            )

        loss = loss1 + 0.8 * loss2
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimiser.step()

        tr_metrics = _evaluate_current(model, data, years, mask_train)
        va_metrics = _evaluate_current(model, data, years, mask_val)

        val_select_value = va_metrics[args.select_metric]
        if np.isnan(val_select_value):
            val_select_value = -1.0
        if val_select_value > best_val:
            best_val = val_select_value
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        log.info(
            f"Epoch {epoch:03d}/{args.epochs}  loss={loss.item():.4f}  "
            f"train_acc={tr_metrics['acc']:.4f} train_bal_acc={tr_metrics['bal_acc']:.4f} "
            f"train_auroc={tr_metrics['auroc']:.4f} train_auprc={tr_metrics['auprc']:.4f} "
            f"train_pos_rate={tr_metrics['pos_rate']:.4f} train_logit_std={tr_metrics['logit_std']:.4f}  "
            f"val_acc={va_metrics['acc']:.4f} val_bal_acc={va_metrics['bal_acc']:.4f} "
            f"val_auroc={va_metrics['auroc']:.4f} val_auprc={va_metrics['auprc']:.4f} "
            f"val_pos_rate={va_metrics['pos_rate']:.4f} val_logit_std={va_metrics['logit_std']:.4f}"
        )

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    if best_state is not None:
        model.load_state_dict(best_state)

    y_val, p_val = _predict_current_probs(model, data, years, mask_val)
    thr_stats = _tune_threshold(y_val, p_val)

    # Task2 threshold tuning (only if we have valid susceptible labels on val)
    thr_stats_t2 = None
    val_sus = mask_val & sus_mask
    if val_sus.any():
        y2_val = y_future[val_sus].detach().cpu().numpy().astype(int)
        p2_val = _predict_future_probs(model, data, years, val_sus)
        thr_stats_t2 = _tune_threshold(y2_val, p2_val)

    checkpoint = {
        "model_state_dict": best_state if best_state is not None else model.state_dict(),
        "config": vars(args),
        "best_val_metric": args.select_metric,
        "best_val_metric_value": best_val,
        "val_threshold_tuned_for_f1": thr_stats["threshold"],
        "val_threshold_tuned_f1": thr_stats["f1"],
        "val_threshold_tuned_bal_acc": thr_stats["bal_acc"],
        "val_threshold_tuned_pos_rate": thr_stats["pos_rate"],
    }
    if thr_stats_t2 is not None:
        checkpoint.update({
            "val_threshold_tuned_for_f1_task2": thr_stats_t2["threshold"],
            "val_threshold_tuned_f1_task2": thr_stats_t2["f1"],
            "val_threshold_tuned_bal_acc_task2": thr_stats_t2["bal_acc"],
            "val_threshold_tuned_pos_rate_task2": thr_stats_t2["pos_rate"],
        })
    torch.save(checkpoint, save_path)
    log.info(f"Saved checkpoint: {save_path}")
    log.info(f"Best val {args.select_metric}: {best_val:.4f}")
    log.info(
        f"Best val threshold (by macro-F1): t={thr_stats['threshold']:.2f} "
        f"F1={thr_stats['f1']:.4f} bal_acc={thr_stats['bal_acc']:.4f} "
        f"pos_rate={thr_stats['pos_rate']:.4f}"
    )
    if thr_stats_t2 is not None:
        log.info(
            f"Best val Task2 threshold (by macro-F1): t={thr_stats_t2['threshold']:.2f} "
            f"F1={thr_stats_t2['f1']:.4f} bal_acc={thr_stats_t2['bal_acc']:.4f} "
            f"pos_rate={thr_stats_t2['pos_rate']:.4f}"
        )

    # Evaluate all available splits with tuned threshold and export results.
    split_names = ["train", "val", "test", "test_no_lineage", "geo_holdout", "lineage_holdout"]
    rows = []
    tuned_t = float(thr_stats["threshold"])
    tuned_t2 = float(thr_stats_t2["threshold"]) if thr_stats_t2 is not None else 0.5
    for split_name in split_names:
        mask = _repair_mask_size(data, split_name, splits_dir, device)
        n_split = int(mask.sum().item())
        if n_split == 0:
            continue
        y_split, p_split = _predict_current_probs(model, data, years, mask)
        m = _evaluate_split_probs(y_split, p_split, tuned_t)
        rows.append({
            "split": split_name,
            "task": "task1_current",
            "n": m["n"],
            "pos": m["pos"],
            "auroc": round(m["auroc"], 4) if not np.isnan(m["auroc"]) else np.nan,
            "auprc": round(m["auprc"], 4) if not np.isnan(m["auprc"]) else np.nan,
            "f1": round(m["f1"], 4),
            "brier": round(m["brier"], 4),
            "threshold": tuned_t,
        })

        # Task2 evaluation on susceptible isolates only
        split_sus = mask & sus_mask
        if split_sus.any():
            y2 = y_future[split_sus].detach().cpu().numpy().astype(int)
            p2 = _predict_future_probs(model, data, years, split_sus)
            m2 = _evaluate_split_probs(y2, p2, tuned_t2)
            rows.append({
                "split": split_name,
                "task": "task2_future",
                "n": m2["n"],
                "pos": m2["pos"],
                "auroc": round(m2["auroc"], 4) if not np.isnan(m2["auroc"]) else np.nan,
                "auprc": round(m2["auprc"], 4) if not np.isnan(m2["auprc"]) else np.nan,
                "f1": round(m2["f1"], 4),
                "brier": round(m2["brier"], 4),
                "threshold": tuned_t2,
            })

    if rows:
        results_df = pd.DataFrame(rows)
        results_path = Path(args.results_path)
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(results_path, index=False)
        log.info(f"Saved PyG split metrics: {results_path}")


if __name__ == "__main__":
    main()
