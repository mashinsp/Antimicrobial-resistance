"""
build_graph.py
==============
Constructs the heterogeneous temporal graph from the merged AMR dataset.

Node types
----------
  isolate         — one node per isolate (BioSample)
  gene_family     — one node per resistance gene family
  sequence_type   — one node per MLST ST
  time_bin        — one node per collection year
  country         — one node per isolation country

Edge types
----------
  isolate--[carries]-->gene_family        isolate has that gene family (COMPLETE)
  isolate--[is_st]-->sequence_type        isolate's MLST assignment
  isolate--[sampled_year]-->time_bin      temporal context
  isolate--[from_country]-->country       geographic context
  gene_family--[co_occurs]-->gene_family  Jaccard co-occurrence ≥ threshold
  sequence_type--[precedes]-->time_bin    ST observed in that year (temporal signal)
  isolate--[hgt_candidate]-->isolate      weak-label HGT transfer (same country,
                                          same year ± 1, different ST, shares
                                          ≥1 carbapenem gene family)

Output
------
  data/processed/graphs/hetero_graph.pt          — PyTorch Geometric HeteroData
  data/processed/graphs/node_id_maps.json        — node type → id → label mappings
  data/processed/graphs/edge_stats.csv           — edge counts per type

Run
---
  python src/build_graph.py --config configs/pipeline_config.yaml --data-dir .
"""

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

log = logging.getLogger("build_graph")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)

# Gene families that appear as node types
GENE_FAMILY_COLS = [
    "carbapenem", "esbl_cephalosporin", "fluoroquinolone",
    "aminoglycoside", "colistin", "other_beta_lactam",
]

# Target leakage guard: the Task-1 label is defined as
# `carbapenem_resistant = (carbapenem == 1)`, so we must not provide the
# carbapenem family as a direct feature or a direct "carries" edge.
NON_LEAK_GENE_FAMILY_COLS = [f for f in GENE_FAMILY_COLS if f != "carbapenem"]


# ── config ───────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── id maps ──────────────────────────────────────────────────────────────────

class NodeIndex:
    """Bidirectional mapping between string label and integer node id."""

    def __init__(self, name: str):
        self.name = name
        self._label2id: dict = {}
        self._id2label: list = []

    def get_or_add(self, label: str) -> int:
        label = str(label)
        if label not in self._label2id:
            self._label2id[label] = len(self._id2label)
            self._id2label.append(label)
        return self._label2id[label]

    def get(self, label: str) -> int | None:
        return self._label2id.get(str(label))

    def __len__(self) -> int:
        return len(self._id2label)

    def to_dict(self) -> dict:
        return {"id2label": self._id2label, "label2id": self._label2id}


# ── node feature builders ─────────────────────────────────────────────────────

def build_isolate_features(df: pd.DataFrame) -> torch.Tensor:
    """
    Numeric feature vector per isolate (used as initial node embedding).
    Includes: genome_size_mb, gc_content, contig_count (log), checkm_completeness,
              n_resistance_families, is_high_risk_st, year (normalised).
    """
    num_cols = [
        "genome_size_mb", "gc_content", "Contigs",
        "checkm_completeness", "n_resistance_families",
        "is_high_risk_st", "year",
    ]
    feats = []
    for col in num_cols:
        if col in df.columns:
            vals = df[col].fillna(df[col].median()).values.astype(np.float32)
            if col == "Contigs":
                vals = np.log1p(vals)
            if col == "year":
                vals = (vals - 2010) / 15.0   # normalise to ~[0,1]
            feats.append(vals)
        else:
            feats.append(np.zeros(len(df), dtype=np.float32))

    # Also add binary gene family flags as node features.
    # IMPORTANT: exclude "carbapenem" because it deterministically defines the Task-1 label
    # (carbapenem_resistant = carbapenem == 1), which would leak the target.
    for fam in GENE_FAMILY_COLS:
        if fam == "carbapenem":
            continue
        if fam in df.columns:
            feats.append(df[fam].fillna(0).values.astype(np.float32))

    feat_matrix = np.stack(feats, axis=1)  # (N_isolates, n_features)
    return torch.tensor(feat_matrix, dtype=torch.float)


# ── edge builders ─────────────────────────────────────────────────────────────

def build_carries_edges(
    df: pd.DataFrame,
    iso_idx: NodeIndex,
    gene_idx: NodeIndex,
) -> tuple[torch.Tensor, torch.Tensor]:
    """isolate --[carries]--> gene_family"""
    src, dst = [], []
    for row in df.itertuples(index=True):
        iso_id = iso_idx.get_or_add(row.biosample)
        for fam in NON_LEAK_GENE_FAMILY_COLS:
            if getattr(row, fam, 0) == 1:
                gene_id = gene_idx.get_or_add(fam)
                src.append(iso_id)
                dst.append(gene_id)
    return torch.tensor(src, dtype=torch.long), torch.tensor(dst, dtype=torch.long)


def build_is_st_edges(
    df: pd.DataFrame,
    iso_idx: NodeIndex,
    st_idx: NodeIndex,
) -> tuple[torch.Tensor, torch.Tensor]:
    """isolate --[is_st]--> sequence_type"""
    src, dst = [], []
    for row in df.itertuples(index=True):
        if pd.isna(row.st):
            continue
        iso_id = iso_idx.get_or_add(row.biosample)
        st_id  = st_idx.get_or_add(row.st)
        src.append(iso_id)
        dst.append(st_id)
    return torch.tensor(src, dtype=torch.long), torch.tensor(dst, dtype=torch.long)


def build_time_edges(
    df: pd.DataFrame,
    iso_idx: NodeIndex,
    time_idx: NodeIndex,
) -> tuple[torch.Tensor, torch.Tensor]:
    """isolate --[sampled_year]--> time_bin"""
    src, dst = [], []
    for row in df.itertuples(index=True):
        if pd.isna(row.year):
            continue
        iso_id  = iso_idx.get_or_add(row.biosample)
        time_id = time_idx.get_or_add(str(int(row.year)))
        src.append(iso_id)
        dst.append(time_id)
    return torch.tensor(src, dtype=torch.long), torch.tensor(dst, dtype=torch.long)


def build_country_edges(
    df: pd.DataFrame,
    iso_idx: NodeIndex,
    country_idx: NodeIndex,
) -> tuple[torch.Tensor, torch.Tensor]:
    """isolate --[from_country]--> country"""
    src, dst = [], []
    for row in df.itertuples(index=True):
        if not isinstance(row.country, str) or row.country == "unknown":
            continue
        iso_id     = iso_idx.get_or_add(row.biosample)
        country_id = country_idx.get_or_add(row.country)
        src.append(iso_id)
        dst.append(country_id)
    return torch.tensor(src, dtype=torch.long), torch.tensor(dst, dtype=torch.long)


def build_gene_cooccurrence_edges(
    df: pd.DataFrame,
    gene_idx: NodeIndex,
    jaccard_threshold: float = 0.3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    gene_family --[co_occurs]--> gene_family
    Two gene families are connected if they co-occur in ≥jaccard_threshold of isolates.
    Only computes for GENE_FAMILY_COLS present in df.
    """
    present = [f for f in GENE_FAMILY_COLS if f in df.columns]
    gene_mat = df[present].fillna(0).values.astype(np.float32)  # (N, n_genes)

    src, dst = [], []
    n = len(present)
    for i in range(n):
        for j in range(i + 1, n):
            a = gene_mat[:, i]
            b = gene_mat[:, j]
            intersection = np.sum((a == 1) & (b == 1))
            union = np.sum((a == 1) | (b == 1))
            jaccard = intersection / union if union > 0 else 0.0
            if jaccard >= jaccard_threshold:
                gi = gene_idx.get_or_add(present[i])
                gj = gene_idx.get_or_add(present[j])
                src += [gi, gj]   # undirected: add both directions
                dst += [gj, gi]

    log.info(f"  Gene co-occurrence edges (Jaccard≥{jaccard_threshold}): {len(src) // 2} pairs")
    return torch.tensor(src, dtype=torch.long), torch.tensor(dst, dtype=torch.long)


def build_hgt_candidate_edges(
    df: pd.DataFrame,
    iso_idx: NodeIndex,
    year_window: int = 1,
    max_edges_per_isolate: int = 10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Weak-label HGT candidate edges between isolates.

    Heuristic criteria (all must hold):
      1. Same country
      2. Collection year within ±year_window
      3. Different sequence type (ST) — cross-lineage transfer
      4. Donor is carbapenem-resistant, recipient is not (direction of transfer)
      5. Not the same isolate

    This is a weak supervision signal, not ground truth.
    Returns (src, dst, edge_weight) where weight = plausibility score.

    NOTE: For very large datasets this becomes O(N²) — the implementation
    below uses pandas groupby to restrict candidate pairs to same
    country × year-window buckets, keeping it tractable.
    """
    log.info("  Building HGT candidate edges (weak supervision) …")

    required = {"biosample", "country", "year", "st", "carbapenem_resistant"}
    if not required.issubset(df.columns):
        log.warning(f"  Missing columns for HGT edges: {required - set(df.columns)}")
        return (
            torch.zeros(0, dtype=torch.long),
            torch.zeros(0, dtype=torch.long),
            torch.zeros(0, dtype=torch.float),
        )

    df_hgt = df[list(required)].copy()
    df_hgt = df_hgt.dropna(subset=["country", "year", "st"])
    df_hgt["year"] = df_hgt["year"].astype(int)

    src_list, dst_list, weight_list = [], [], []

    # Group by country to limit candidates
    for country, grp in df_hgt.groupby("country"):
        if len(grp) < 2:
            continue
        resistant = grp[grp["carbapenem_resistant"] == 1]
        susceptible = grp[grp["carbapenem_resistant"] == 0]

        if len(resistant) == 0 or len(susceptible) == 0:
            continue

        # For each resistant isolate (potential donor), find susceptible
        # recipients in the same country within ±year_window and different ST
        for _, donor in resistant.iterrows():
            year_lo = donor["year"] - year_window
            year_hi = donor["year"] + year_window
            candidates = susceptible[
                (susceptible["year"].between(year_lo, year_hi)) &
                (susceptible["st"] != donor["st"])
            ]

            if len(candidates) == 0:
                continue

            # Limit fan-out per donor to avoid graph explosions
            if len(candidates) > max_edges_per_isolate:
                candidates = candidates.sample(
                    max_edges_per_isolate, random_state=42
                )

            for _, recipient in candidates.iterrows():
                donor_id    = iso_idx.get(donor["biosample"])
                recipient_id = iso_idx.get(recipient["biosample"])
                if donor_id is None or recipient_id is None:
                    continue
                # Plausibility weight: 1.0 if same year, 0.5 if ±1 year
                weight = 1.0 if donor["year"] == recipient["year"] else 0.5
                src_list.append(donor_id)
                dst_list.append(recipient_id)
                weight_list.append(weight)

    log.info(f"  HGT candidate edges: {len(src_list):,}")
    return (
        torch.tensor(src_list, dtype=torch.long),
        torch.tensor(dst_list, dtype=torch.long),
        torch.tensor(weight_list, dtype=torch.float),
    )


# ── split mask ────────────────────────────────────────────────────────────────

def build_split_masks(
    df: pd.DataFrame,
    iso_idx: NodeIndex,
    splits: dict[str, pd.DataFrame],
) -> dict[str, torch.Tensor]:
    """
    Return boolean node masks for each split.
    The graph is built from the full merged dataset; masks indicate which
    isolate nodes belong to each split for training / evaluation.
    """
    n_isolates = len(iso_idx)
    masks = {}
    for split_name, split_df in splits.items():
        mask = torch.zeros(n_isolates, dtype=torch.bool)
        for bs in split_df["biosample"].dropna():
            idx = iso_idx.get(str(bs))
            if idx is not None:
                mask[idx] = True
        masks[split_name] = mask
        log.info(f"  Mask '{split_name}': {mask.sum().item():,} isolate nodes")
    return masks


# ── main graph builder ────────────────────────────────────────────────────────

def build_heterogeneous_graph(
    merged: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    cfg: dict,
    output_dir: Path,
) -> None:
    """
    Build and save a PyTorch Geometric HeteroData object.
    """
    try:
        from torch_geometric.data import HeteroData
    except ImportError:
        log.error(
            "PyTorch Geometric not installed. "
            "pip install torch-geometric  (after installing PyTorch)"
        )
        return

    log.info("Building heterogeneous graph …")

    # Deduplicate by biosample so node features, labels, and masks align.
    # (Splits and downstream code assume 1 node per biosample.)
    if "biosample" not in merged.columns:
        raise ValueError("Merged table must contain a 'biosample' column.")
    n_before = len(merged)
    merged = merged.copy()
    merged["biosample"] = merged["biosample"].astype(str)
    merged = merged.drop_duplicates("biosample", keep="first").reset_index(drop=True)
    n_after = len(merged)
    if n_after != n_before:
        log.warning(f"Deduplicated merged table by biosample: {n_before:,} → {n_after:,}")

    # ── Node index registries ──────────────────────────────────
    iso_idx     = NodeIndex("isolate")
    gene_idx    = NodeIndex("gene_family")
    st_idx      = NodeIndex("sequence_type")
    time_idx    = NodeIndex("time_bin")
    country_idx = NodeIndex("country")

    # Register all isolate nodes first (preserves order)
    for bs in merged["biosample"]:
        iso_idx.get_or_add(str(bs))

    log.info(f"  Registered {len(iso_idx):,} isolate nodes")

    # ── Node features ──────────────────────────────────────────
    data = HeteroData()

    data["isolate"].x = build_isolate_features(merged)
    data["isolate"].biosample = list(merged["biosample"])
    # Store key metadata for downstream labeling/evaluation (e.g., Task 2)
    if "st" in merged.columns:
        data["isolate"].st = list(merged["st"].astype(str))
    if "country" in merged.columns:
        data["isolate"].country = list(merged["country"].astype(str))
    data["isolate"].y = torch.tensor(
        merged["carbapenem_resistant"].fillna(0).values.astype(np.int64),
        dtype=torch.long,
    )
    data["isolate"].year = torch.tensor(
        merged["year"].fillna(0).values.astype(np.int64),
        dtype=torch.long,
    )

    # Lightweight features for non-isolate nodes (embedding will be learned)
    # Gene family: index as feature
    for fam in NON_LEAK_GENE_FAMILY_COLS:
        gene_idx.get_or_add(fam)
    data["gene_family"].x = torch.eye(len(gene_idx), dtype=torch.float)

    # ── Edges ──────────────────────────────────────────────────
    log.info("  Building edges …")

    # carries
    src, dst = build_carries_edges(merged, iso_idx, gene_idx)
    data["isolate", "carries", "gene_family"].edge_index = torch.stack([src, dst])
    log.info(f"    carries: {len(src):,} edges")

    # is_st
    src, dst = build_is_st_edges(merged, iso_idx, st_idx)
    data["isolate", "is_st", "sequence_type"].edge_index = torch.stack([src, dst])
    data["sequence_type"].x = torch.eye(len(st_idx), dtype=torch.float)
    log.info(f"    is_st: {len(src):,} edges")

    # sampled_year
    src, dst = build_time_edges(merged, iso_idx, time_idx)
    data["isolate", "sampled_year", "time_bin"].edge_index = torch.stack([src, dst])
    data["time_bin"].x = torch.eye(len(time_idx), dtype=torch.float)
    log.info(f"    sampled_year: {len(src):,} edges")

    # from_country
    src, dst = build_country_edges(merged, iso_idx, country_idx)
    data["isolate", "from_country", "country"].edge_index = torch.stack([src, dst])
    data["country"].x = torch.eye(len(country_idx), dtype=torch.float)
    log.info(f"    from_country: {len(src):,} edges")

    # gene co-occurrence (undirected)
    src, dst = build_gene_cooccurrence_edges(merged, gene_idx, jaccard_threshold=0.3)
    if len(src) > 0:
        data["gene_family", "co_occurs", "gene_family"].edge_index = torch.stack([src, dst])
    log.info(f"    co_occurs: {len(src):,} edges")

    # HGT candidates (directed, weak supervision)
    src, dst, weights = build_hgt_candidate_edges(merged, iso_idx)
    if len(src) > 0:
        data["isolate", "hgt_candidate", "isolate"].edge_index = torch.stack([src, dst])
        data["isolate", "hgt_candidate", "isolate"].edge_attr = weights.unsqueeze(1)
    log.info(f"    hgt_candidate: {len(src):,} edges")

    # ── Split masks ────────────────────────────────────────────
    masks = build_split_masks(merged, iso_idx, splits)
    for split_name, mask in masks.items():
        setattr(data["isolate"], f"mask_{split_name}", mask)

    # ── Summary ────────────────────────────────────────────────
    log.info(f"\n  Graph summary:")
    log.info(f"    isolate nodes:       {data['isolate'].x.shape[0]:,}")
    log.info(f"    gene_family nodes:   {data['gene_family'].x.shape[0]}")
    log.info(f"    sequence_type nodes: {data['sequence_type'].x.shape[0]}")
    log.info(f"    time_bin nodes:      {data['time_bin'].x.shape[0]}")
    log.info(f"    country nodes:       {data['country'].x.shape[0]}")

    # ── Save ──────────────────────────────────────────────────
    output_dir.mkdir(parents=True, exist_ok=True)
    graph_path = output_dir / "hetero_graph.pt"
    torch.save(data, graph_path)
    log.info(f"\n  Graph saved → {graph_path}")

    # Save node id maps
    id_maps = {
        "isolate": iso_idx.to_dict(),
        "gene_family": gene_idx.to_dict(),
        "sequence_type": st_idx.to_dict(),
        "time_bin": time_idx.to_dict(),
        "country": country_idx.to_dict(),
    }
    maps_path = output_dir / "node_id_maps.json"
    with open(maps_path, "w") as f:
        json.dump(id_maps, f, indent=2)
    log.info(f"  Node ID maps saved → {maps_path}")

    # Save edge stats
    edge_rows = []
    for edge_type in data.edge_types:
        ei = data[edge_type].edge_index
        edge_rows.append({
            "edge_type": "__".join(edge_type),
            "n_edges": ei.shape[1],
            "src_type": edge_type[0],
            "dst_type": edge_type[2],
            "relation": edge_type[1],
        })
    edge_stats = pd.DataFrame(edge_rows)
    stats_path = output_dir / "edge_stats.csv"
    edge_stats.to_csv(stats_path, index=False)
    log.info(f"  Edge stats saved → {stats_path}")

    return data


# ── main ──────────────────────────────────────────────────────────────────────

def main(config_path: str, data_dir: str = ".") -> None:
    cfg = load_config(config_path)

    proc_dir   = Path(data_dir) / cfg["paths"]["processed_dir"]
    splits_dir = Path(data_dir) / cfg["paths"]["splits_dir"]
    graph_dir  = Path(data_dir) / cfg["paths"]["graph_dir"]

    # Load merged dataset
    merged_path = proc_dir / "merged_kp.csv"
    if not merged_path.exists():
        log.error(f"Merged dataset not found: {merged_path}  — run preprocess.py first")
        return
    merged = pd.read_csv(merged_path)
    log.info(f"Loaded merged dataset: {len(merged):,} isolates")

    # Load splits (for mask assignment)
    split_names = ["train", "val", "test", "geo_holdout", "lineage_holdout"]
    splits = {}
    for name in split_names:
        p = splits_dir / f"{name}.csv"
        if p.exists():
            splits[name] = pd.read_csv(p)

    build_heterogeneous_graph(merged, splits, cfg, graph_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build AMR heterogeneous graph")
    parser.add_argument("--config", default="configs/pipeline_config.yaml")
    parser.add_argument("--data-dir", default=".")
    args = parser.parse_args()
    main(args.config, args.data_dir)
