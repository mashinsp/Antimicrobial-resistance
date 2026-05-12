# Snakemake pipeline for AMR forecasting
# Run: snakemake --cores 4 --configfile configs/pipeline_config.yaml
# ---------------------------------------------------------------

configfile: "configs/pipeline_config.yaml"

DATA_DIR    = "."
PROC_DIR    = "data/processed"
SPLITS_DIR  = "data/splits"
GRAPH_DIR   = "data/processed/graphs"
MODELS_DIR  = "data/processed/baseline_models"


# ── target: build everything ─────────────────────────────────────
rule all:
    input:
        f"{PROC_DIR}/merged_kp.parquet",
        f"{PROC_DIR}/feature_matrix.parquet",
        f"{SPLITS_DIR}/train.parquet",
        f"{SPLITS_DIR}/val.parquet",
        f"{SPLITS_DIR}/test.parquet",
        f"{SPLITS_DIR}/geo_holdout.parquet",
        f"{SPLITS_DIR}/lineage_holdout.parquet",
        f"{PROC_DIR}/baseline_results.csv",
        f"{GRAPH_DIR}/hetero_graph.pt",
        f"{GRAPH_DIR}/edge_stats.csv",


# ── step 1: preprocessing ────────────────────────────────────────
rule preprocess:
    input:
        ncbi   = "data/raw/isolates.csv",
        bvbrc  = "data/raw/BVBRC_genome_3_.csv",
        config = "configs/pipeline_config.yaml",
    output:
        merged   = f"{PROC_DIR}/merged_kp.parquet",
        features = f"{PROC_DIR}/feature_matrix.parquet",
        train    = f"{SPLITS_DIR}/train.parquet",
        val      = f"{SPLITS_DIR}/val.parquet",
        test     = f"{SPLITS_DIR}/test.parquet",
        geo      = f"{SPLITS_DIR}/geo_holdout.parquet",
        lineage  = f"{SPLITS_DIR}/lineage_holdout.parquet",
    log:
        "logs/preprocess.log",
    shell:
        """
        python src/preprocess.py \
            --config {input.config} \
            --data-dir {DATA_DIR} \
            2>&1 | tee {log}
        """


# ── step 2: baselines ────────────────────────────────────────────
rule baselines:
    input:
        train   = f"{SPLITS_DIR}/train.parquet",
        val     = f"{SPLITS_DIR}/val.parquet",
        test    = f"{SPLITS_DIR}/test.parquet",
        geo     = f"{SPLITS_DIR}/geo_holdout.parquet",
        lineage = f"{SPLITS_DIR}/lineage_holdout.parquet",
        config  = "configs/pipeline_config.yaml",
    output:
        results = f"{PROC_DIR}/baseline_results.csv",
    log:
        "logs/baselines.log",
    shell:
        """
        python src/baselines.py \
            --config {input.config} \
            --data-dir {DATA_DIR} \
            2>&1 | tee {log}
        """


# ── step 3: graph construction ───────────────────────────────────
rule build_graph:
    input:
        merged  = f"{PROC_DIR}/merged_kp.parquet",
        train   = f"{SPLITS_DIR}/train.parquet",
        val     = f"{SPLITS_DIR}/val.parquet",
        test    = f"{SPLITS_DIR}/test.parquet",
        geo     = f"{SPLITS_DIR}/geo_holdout.parquet",
        lineage = f"{SPLITS_DIR}/lineage_holdout.parquet",
        config  = "configs/pipeline_config.yaml",
    output:
        graph      = f"{GRAPH_DIR}/hetero_graph.pt",
        edge_stats = f"{GRAPH_DIR}/edge_stats.csv",
        id_maps    = f"{GRAPH_DIR}/node_id_maps.json",
    log:
        "logs/build_graph.log",
    shell:
        """
        python src/build_graph.py \
            --config {input.config} \
            --data-dir {DATA_DIR} \
            2>&1 | tee {log}
        """


# ── utility: clean processed outputs ────────────────────────────
rule clean:
    shell:
        """
        rm -rf data/processed data/splits logs
        echo "Cleaned processed data and logs"
        """
