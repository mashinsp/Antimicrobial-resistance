"""
preprocess.py
=============
Step 1 of the AMR forecasting pipeline.

Inputs
------
  data/raw/isolates.csv       — NCBI Pathogen K. pneumoniae isolates
  data/raw/BVBRC_genome_3_.csv — BV-BRC K. pneumoniae genome metadata

Outputs
-------
  data/processed/merged_kp.parquet      — joined, QC-filtered dataset
  data/processed/amr_labels.parquet     — structured AMR labels per isolate
  data/processed/feature_matrix.parquet — numeric/categorical feature matrix

Run
---
  python src/preprocess.py --config configs/pipeline_config.yaml
"""

import argparse
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# ── logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("preprocess")


# ── config ───────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── loaders ──────────────────────────────────────────────────────────────────

def load_ncbi_isolates(path: str) -> pd.DataFrame:
    """Load NCBI Pathogen isolates, keep only K. pneumoniae."""
    log.info(f"Loading NCBI Pathogen isolates from {path}")
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.lstrip("#").str.strip()
    kp = df[df["Organism group"] == "Klebsiella pneumoniae"].copy()
    log.info(f"  {len(kp):,} K. pneumoniae rows")
    return kp


def load_bvbrc_genomes(path: str) -> pd.DataFrame:
    """Load BV-BRC genome metadata, keep only K. pneumoniae."""
    log.info(f"Loading BV-BRC genomes from {path}")
    df = pd.read_csv(path, low_memory=False)
    kp = df[df["Species"] == "Klebsiella pneumoniae"].copy()
    log.info(f"  {len(kp):,} K. pneumoniae genomes")
    return kp


# ── AMR genotype parser ───────────────────────────────────────────────────────

# Pre-compiled pattern: gene_name=SUFFIX
_ENTRY_RE = re.compile(r"^(.+?)=([A-Z_]+)$")


def parse_amr_genotypes(
    genotype_str: str,
    gene_families: dict,
    include_suffixes: list,
) -> dict:
    """
    Parse one AMR genotype string into a dict of binary labels
    (one per gene family listed in config).

    Parameters
    ----------
    genotype_str : str
        e.g. "blaKPC-2=COMPLETE,blaNDM-1=COMPLETE,blaSHV-11=COMPLETE"
    gene_families : dict
        config['resistance_genes'] — maps family_name → [gene prefixes]
    include_suffixes : list
        only these suffixes are counted as 'present' (e.g. COMPLETE, POINT)

    Returns
    -------
    dict  key = family_name, value = 0/1 binary label
          + 'raw_gene_list' = list of (gene, suffix) tuples for full detail
    """
    result = {family: 0 for family in gene_families}
    result["raw_gene_list"] = []

    if not isinstance(genotype_str, str) or not genotype_str.strip():
        return result

    for entry in genotype_str.split(","):
        entry = entry.strip()
        m = _ENTRY_RE.match(entry)
        if not m:
            continue
        gene, suffix = m.group(1), m.group(2)
        result["raw_gene_list"].append((gene, suffix))

        if suffix not in include_suffixes:
            continue

        for family, prefixes in gene_families.items():
            for prefix in prefixes:
                if gene.startswith(prefix):
                    result[family] = 1
                    break

    return result


def build_amr_label_table(kp_iso: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Apply parse_amr_genotypes to every isolate row.
    Returns a dataframe with one column per gene family + metadata columns.
    """
    log.info("Parsing AMR genotype strings …")
    gene_families = cfg["resistance_genes"]
    include_suffixes = cfg["amr_include_suffixes"]

    parsed = kp_iso["AMR genotypes"].apply(
        lambda x: parse_amr_genotypes(x, gene_families, include_suffixes)
    )
    labels_df = pd.json_normalize(parsed)

    # Drop raw_gene_list from the numeric label table
    # (keep it as a separate column for inspection)
    raw_genes = labels_df.pop("raw_gene_list")
    labels_df.index = kp_iso.index
    labels_df["raw_gene_list"] = raw_genes

    # Composite binary: any carbapenem gene present
    labels_df["carbapenem_resistant"] = (labels_df["carbapenem"] == 1).astype(int)

    # Multi-drug resistant: resistant to ≥3 drug classes
    drug_class_cols = list(gene_families.keys())
    labels_df["mdr"] = (labels_df[drug_class_cols].sum(axis=1) >= 3).astype(int)

    # Count of distinct resistance gene families
    labels_df["n_resistance_families"] = labels_df[drug_class_cols].sum(axis=1)

    log.info(
        f"  Carbapenem resistant: {labels_df['carbapenem_resistant'].sum():,} / {len(labels_df):,}"
    )
    log.info(
        f"  MDR (≥3 families): {labels_df['mdr'].sum():,}"
    )
    return labels_df


# ── QC filters ────────────────────────────────────────────────────────────────

def apply_bvbrc_qc(bvbrc: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Apply genome quality filters from config to the BV-BRC table."""
    qf = cfg["quality_filters"]
    n0 = len(bvbrc)

    # Completeness
    mask = bvbrc["CheckM Completeness"].fillna(0) >= qf["checkm_completeness_min"]
    bvbrc = bvbrc[mask]
    log.info(f"  QC: CheckM completeness ≥{qf['checkm_completeness_min']}% → {len(bvbrc):,} (dropped {n0 - len(bvbrc):,})")

    # Contamination (many rows are NaN — treat NaN as 0 = unknown/clean)
    n1 = len(bvbrc)
    mask = bvbrc["CheckM Contamination"].fillna(0) <= qf["checkm_contamination_max"]
    bvbrc = bvbrc[mask]
    log.info(f"  QC: CheckM contamination ≤{qf['checkm_contamination_max']}% → {len(bvbrc):,} (dropped {n1 - len(bvbrc):,})")

    # Contig count
    n2 = len(bvbrc)
    mask = bvbrc["Contigs"].fillna(9999) <= qf["contig_count_max"]
    bvbrc = bvbrc[mask]
    log.info(f"  QC: Contigs ≤{qf['contig_count_max']} → {len(bvbrc):,} (dropped {n2 - len(bvbrc):,})")

    # Genome size
    n3 = len(bvbrc)
    mask = (
        bvbrc["Size"].fillna(0).between(qf["genome_size_min_bp"], qf["genome_size_max_bp"])
    )
    bvbrc = bvbrc[mask]
    log.info(f"  QC: Genome size {qf['genome_size_min_bp'] // 1e6:.0f}–{qf['genome_size_max_bp'] // 1e6:.0f} Mb → {len(bvbrc):,} (dropped {n3 - len(bvbrc):,})")

    # Require Assembly Accession
    if qf["require_assembly_accession"]:
        n4 = len(bvbrc)
        bvbrc = bvbrc[bvbrc["Assembly Accession"].notna()]
        log.info(f"  QC: Assembly Accession required → {len(bvbrc):,} (dropped {n4 - len(bvbrc):,})")

    return bvbrc.copy()


def parse_st(mlst_str: str) -> str | None:
    """Extract the numeric ST from MLST strings like 'MLST.klebsiella.258'."""
    if not isinstance(mlst_str, str):
        return None
    m = re.search(r"\.(\d+)$", mlst_str)
    return m.group(1) if m else None


def normalise_isolation_source(source: str) -> str:
    """Bucket free-text isolation source into broad clinical categories."""
    if not isinstance(source, str):
        return "unknown"
    s = source.lower()
    if any(t in s for t in ["blood", "bacter", "sepsis", "septic", "bssi"]):
        return "blood"
    if any(t in s for t in ["urin", "bladder", "renal", "kidney", "uti"]):
        return "urine"
    if any(t in s for t in ["sput", "lung", "bronch", "trachea", "respir", "throat", "nasal", "naso"]):
        return "respiratory"
    if any(t in s for t in ["stool", "fece", "feces", "fecal", "rectal", "bowel", "colon", "intestin"]):
        return "gastrointestinal"
    if any(t in s for t in ["wound", "skin", "abscess", "swab", "soft tissue"]):
        return "wound_skin"
    if any(t in s for t in ["csf", "cerebro"]):
        return "csf"
    if any(t in s for t in ["environment", "water", "soil", "food", "animal feed", "plant"]):
        return "environmental"
    if any(t in s for t in ["animal", "cow", "pig", "chicken", "dog", "cat", "bird", "poultry"]):
        return "animal"
    return "other_clinical"


def normalise_host(host_str: str) -> str:
    if not isinstance(host_str, str):
        return "unknown"
    h = host_str.lower()
    if any(t in h for t in ["human", "homo", "patient", "person"]):
        return "human"
    if any(t in h for t in ["cow", "bovine", "cattle"]):
        return "bovine"
    if any(t in h for t in ["chicken", "poultry", "avian", "bird"]):
        return "avian"
    if any(t in h for t in ["pig", "swine", "porcine"]):
        return "porcine"
    if any(t in h for t in ["dog", "cat", "canine", "feline"]):
        return "companion_animal"
    if any(t in h for t in ["environ", "water", "soil"]):
        return "environmental"
    return "other"


# ── join & feature engineering ────────────────────────────────────────────────

def build_merged_dataset(
    kp_iso: pd.DataFrame,
    kp_bvbrc: pd.DataFrame,
    amr_labels: pd.DataFrame,
    cfg: dict,
) -> pd.DataFrame:
    """
    Inner-join NCBI isolates (AMR labels) with BV-BRC (genomic metadata)
    on BioSample accession. Adds all derived features.
    """
    log.info("Joining NCBI isolates with BV-BRC genomes on BioSample …")

    bvbrc_slim = kp_bvbrc[[
        "BioSample Accession", "Assembly Accession", "SRA Accession",
        "Genome ID", "Collection Year", "Collection Date",
        "Contigs", "Size", "GC Content", "MLST",
        "Isolation Country", "Isolation Source",
        "Host Name", "Host Common Name",
        "CheckM Completeness", "CheckM Contamination",
        "Contig N50", "Contig L50",
    ]].rename(columns={
        "BioSample Accession": "biosample",
        "Assembly Accession": "assembly_accession",
        "SRA Accession": "sra_accession",
        "Genome ID": "genome_id",
        "Collection Year": "collection_year_bvbrc",
        "Collection Date": "collection_date_bvbrc",
        "GC Content": "gc_content",
        "MLST": "mlst_raw",
        "Isolation Country": "country_bvbrc",
        "Isolation Source": "isolation_source_bvbrc",
        "Host Name": "host_name",
        "Host Common Name": "host_common",
        "CheckM Completeness": "checkm_completeness",
        "CheckM Contamination": "checkm_contamination",
        "Contig N50": "contig_n50",
        "Contig L50": "contig_l50",
    })

    ncbi_slim = kp_iso[[
        "BioSample", "Strain", "Isolate", "Create date",
        "Location", "Isolation source", "Isolation type",
        "SNP cluster", "Assembly",
    ]].rename(columns={
        "BioSample": "biosample",
        "Create date": "ncbi_create_date",
        "Location": "country_ncbi",
        "Isolation source": "isolation_source_ncbi",
        "Isolation type": "isolation_type",
        "Assembly": "ncbi_assembly",
    })
    # Attach original NCBI index as a column before any merging
    ncbi_slim = ncbi_slim.reset_index(drop=False).rename(columns={"index": "_ncbi_idx"})

    merged = ncbi_slim.merge(bvbrc_slim, on="biosample", how="inner")
    log.info(f"  Merged rows: {len(merged):,}")

    # Attach AMR labels via the preserved NCBI index column
    label_cols = [c for c in amr_labels.columns if c != "raw_gene_list"]
    labels_reset = amr_labels[label_cols].reset_index(drop=False).rename(columns={"index": "_ncbi_idx"})
    merged = merged.merge(labels_reset, on="_ncbi_idx", how="left").drop(columns=["_ncbi_idx"])
    merged = merged.reset_index(drop=True)

    # ── Temporal features ──────────────────────────────────────
    merged["ncbi_create_date"] = pd.to_datetime(merged["ncbi_create_date"], errors="coerce")
    merged["year_ncbi"] = merged["ncbi_create_date"].dt.year

    # Use BV-BRC collection year when available, else fall back to NCBI create year
    merged["collection_year_bvbrc"] = pd.to_numeric(
        merged["collection_year_bvbrc"], errors="coerce"
    )
    merged["year"] = merged["collection_year_bvbrc"].combine_first(
        merged["year_ncbi"]
    ).astype("Int64")

    qf = cfg["quality_filters"]
    n_before = len(merged)
    merged = merged[
        merged["year"].between(qf["collection_year_min"], qf["collection_year_max"])
    ]
    log.info(
        f"  Year filter {qf['collection_year_min']}–{qf['collection_year_max']}: "
        f"{len(merged):,} (dropped {n_before - len(merged):,})"
    )

    # ── Derived features ───────────────────────────────────────
    merged["st"] = merged["mlst_raw"].apply(parse_st)
    merged["isolation_source_category"] = merged["isolation_source_bvbrc"].apply(
        normalise_isolation_source
    )
    merged["host_category"] = merged["host_common"].apply(normalise_host)

    # Country: prefer BV-BRC (more standardised)
    merged["country"] = merged["country_bvbrc"].combine_first(merged["country_ncbi"])

    # Genome size in Mb
    merged["genome_size_mb"] = merged["Size"] / 1e6

    # Year bin (for graph time nodes)
    merged["year_bin"] = merged["year"].astype(str)

    # Is this a known high-risk ST?
    high_risk_sts = {"258", "11", "307", "147", "512", "15"}
    merged["is_high_risk_st"] = merged["st"].isin(high_risk_sts).astype(int)

    log.info(f"  Final merged dataset: {len(merged):,} isolates")
    log.info(
        f"  Carbapenem resistant: "
        f"{merged['carbapenem_resistant'].sum():,} "
        f"({merged['carbapenem_resistant'].mean() * 100:.1f}%)"
    )
    return merged.reset_index(drop=True)


# ── temporal splits ───────────────────────────────────────────────────────────

def make_temporal_splits(merged: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    """
    Create strictly time-based train / val / test splits.
    Also creates geographic and lineage holdout subsets.
    No random shuffling — chronological only.
    """
    sp = cfg["splits"]
    geo_holdout = set(sp["geo_holdout_countries"])
    lineage_holdout = {str(st) for st in sp["lineage_holdout_st"]}

    # Remove geographic holdout from main splits
    main = merged[~merged["country"].isin(geo_holdout)].copy()
    geo_ho = merged[merged["country"].isin(geo_holdout)].copy()

    train = main[main["year"] <= sp["train_end_year"]].copy()
    val   = main[
        main["year"].between(sp["val_start_year"], sp["val_end_year"])
    ].copy()
    test  = main[main["year"] >= sp["test_start_year"]].copy()

    # Lineage holdout: pull ST258 / ST11 rows from test set
    lineage_ho = test[test["st"].isin(lineage_holdout)].copy()
    test_no_lineage = test[~test["st"].isin(lineage_holdout)].copy()

    splits = {
        "train": train,
        "val": val,
        "test": test,
        "test_no_lineage": test_no_lineage,
        "geo_holdout": geo_ho,
        "lineage_holdout": lineage_ho,
    }

    log.info("── Temporal splits ────────────────────────────────────────")
    for name, df in splits.items():
        if len(df) == 0:
            log.warning(f"  {name}: EMPTY")
            continue
        pos = df["carbapenem_resistant"].sum()
        log.info(
            f"  {name:20s}: {len(df):>7,} isolates | "
            f"carbapenem resistant: {pos:>6,} ({pos / len(df) * 100:.1f}%) | "
            f"years {int(df['year'].min())}–{int(df['year'].max())}"
        )
    return splits


# ── feature matrix ────────────────────────────────────────────────────────────

def build_feature_matrix(merged: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Build a numeric/categorical feature matrix suitable for baseline classifiers.
    All one-hot encoding is deferred to the model layer; this returns the
    structured feature table with clearly typed columns.
    """
    gene_families = list(cfg["resistance_genes"].keys())

    feature_cols = [
        "biosample", "assembly_accession", "sra_accession", "year", "year_bin",
        "country", "st", "isolation_source_category", "host_category",
        "genome_size_mb", "gc_content", "Contigs", "contig_n50",
        "checkm_completeness", "is_high_risk_st",
        # AMR gene family binary labels
        *gene_families,
        # Derived label columns
        "carbapenem_resistant", "mdr", "n_resistance_families",
    ]

    # Keep only columns that exist in merged
    available = [c for c in feature_cols if c in merged.columns]
    missing = set(feature_cols) - set(available)
    if missing:
        log.warning(f"  Feature columns not found (will be skipped): {missing}")

    feat = merged[available].copy()

    # Impute numeric columns with median
    num_cols = feat.select_dtypes(include=[np.number]).columns.tolist()
    label_cols = ["carbapenem_resistant", "mdr", "n_resistance_families"] + gene_families
    impute_cols = [c for c in num_cols if c not in label_cols]
    feat[impute_cols] = feat[impute_cols].fillna(feat[impute_cols].median())

    # Categorical nulls → 'unknown'
    cat_cols = feat.select_dtypes(include=["object"]).columns.tolist()
    feat[cat_cols] = feat[cat_cols].fillna("unknown")

    log.info(f"Feature matrix: {feat.shape[0]:,} rows × {feat.shape[1]} columns")
    return feat


# ── summary report ────────────────────────────────────────────────────────────

def print_summary(merged: pd.DataFrame, splits: dict, cfg: dict) -> None:
    gene_families = list(cfg["resistance_genes"].keys())
    sep = "─" * 60
    print(f"\n{sep}")
    print("  AMR FORECASTING DATASET SUMMARY")
    print(sep)
    print(f"  Organism : Klebsiella pneumoniae")
    print(f"  Target   : carbapenem resistance")
    print(f"  Total    : {len(merged):,} isolates (post-QC, post-join)")
    print(f"  Positive : {merged['carbapenem_resistant'].sum():,} ({merged['carbapenem_resistant'].mean()*100:.1f}%)")
    print(f"  MDR      : {merged['mdr'].sum():,} ({merged['mdr'].mean()*100:.1f}%)")
    print(f"\n  Carbapenem gene breakdown:")
    for gene in ["blaKPC", "blaNDM", "blaOXA-48", "blaVIM", "blaIMP"]:
        # Count from raw_gene_list not available here — use family label
        pass
    print(f"\n  Gene family prevalence:")
    for fam in gene_families:
        if fam in merged.columns:
            n = int(merged[fam].sum())
            print(f"    {fam:<30s}: {n:>6,} ({n / len(merged) * 100:.1f}%)")
    print(f"\n  Splits:")
    for name, df in splits.items():
        if len(df) > 0:
            pos = int(df["carbapenem_resistant"].sum())
            ymin, ymax = int(df["year"].min()), int(df["year"].max())
            print(f"    {name:<22s}: {len(df):>7,}  pos={pos:>6,}  years {ymin}–{ymax}")
    print(sep)


# ── main ──────────────────────────────────────────────────────────────────────

def main(config_path: str, data_dir: str = ".") -> None:
    cfg = load_config(config_path)

    # Resolve paths relative to the data_dir argument
    def rp(key):
        return Path(data_dir) / cfg["paths"][key]

    # ── Load ──────────────────────────────────────────────────
    kp_iso   = load_ncbi_isolates(rp("raw_ncbi_isolates"))
    kp_bvbrc = load_bvbrc_genomes(rp("raw_bvbrc_genomes"))

    # ── QC ────────────────────────────────────────────────────
    log.info("Applying BV-BRC quality filters …")
    kp_bvbrc = apply_bvbrc_qc(kp_bvbrc, cfg)

    # ── Labels ────────────────────────────────────────────────
    amr_labels = build_amr_label_table(kp_iso, cfg)

    # ── Merge ─────────────────────────────────────────────────
    merged = build_merged_dataset(kp_iso, kp_bvbrc, amr_labels, cfg)

    # ── Splits ────────────────────────────────────────────────
    splits = make_temporal_splits(merged, cfg)

    # ── Feature matrix ────────────────────────────────────────
    features = build_feature_matrix(merged, cfg)

    # ── Save ──────────────────────────────────────────────────
    proc_dir = Path(data_dir) / cfg["paths"]["processed_dir"]
    splits_dir = Path(data_dir) / cfg["paths"]["splits_dir"]
    proc_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    merged.to_csv(proc_dir / "merged_kp.parquet".replace(".parquet",".csv"), index=False)
    log.info(f"Saved → {proc_dir / 'merged_kp.parquet'}")

    features.to_csv(proc_dir / "feature_matrix.parquet".replace(".parquet",".csv"), index=False)
    log.info(f"Saved → {proc_dir / 'feature_matrix.parquet'}")

    for name, df in splits.items():
        out = splits_dir / f"{name}.parquet"
        df.to_csv(str(out).replace(".parquet",".csv"), index=False)
        log.info(f"Saved → {out}")

    # ── Summary ───────────────────────────────────────────────
    print_summary(merged, splits, cfg)


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AMR preprocessing pipeline")
    parser.add_argument(
        "--config", default="configs/pipeline_config.yaml", help="Path to config YAML"
    )
    parser.add_argument(
        "--data-dir", default=".", help="Root directory (config paths are relative to this)"
    )
    args = parser.parse_args()
    main(args.config, args.data_dir)
