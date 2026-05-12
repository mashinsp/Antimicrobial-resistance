# AMR-Forecaster

**Evolution-aware antimicrobial resistance forecasting using temporal heterogeneous graph neural networks**

AMR-Forecaster is a reproducible machine learning pipeline for predicting **current resistance**, **future resistance acquisition**, and **HGT-associated dissemination risk** in *Klebsiella pneumoniae*. It combines pan-genome-aware preprocessing, temporal train/validation/test splits, heterogeneous graph construction, classical baselines, and a graph neural network model to forecast carbapenem resistance under real-world epidemiological drift.

## Why this project

Antimicrobial resistance (AMR) is driven not only by SNPs, but also by accessory genome content, plasmids, horizontal gene transfer, and changing population structure. This project was built to model those dynamics directly using temporal graph learning rather than static genotype-to-phenotype classification.

## Paper

**Temporal heterogeneous graph learning for forecasting antimicrobial resistance acquisition and HGT-driven dissemination**

Target organism: *Klebsiella pneumoniae*  
Target drug class: Carbapenems

## Key results

- **Task 2 GNN AUROC (validation): 0.937**
- **RF baseline AUROC (Task 2): 0.753**
- **Geo holdout AUROC: 0.908**
- **Novel validation AUROC: 0.942**
- **HGT head AUROC (validation): 0.989**
- **Task 2 calibration ECE: 0.151**

### Ablation summary

| Feature set | Task 2 val AUROC |
|---|---:|
| Gene PA only | 0.580 |
| Gene PA + metadata | 0.803 |
| Gene PA + metadata + year | 0.806 |
| GNN (no Time2Vec) | 0.935 |
| GNN + Time2Vec | 0.935 |
| GNN + Time2Vec + HGT degree | 0.935 |

Graph structure adds the largest lift over flat baselines, while Time2Vec improves calibration and Brier score.

## What is included

This repository contains a full end-to-end AMR forecasting pipeline:

1. **Preprocessing**
   - Joins NCBI Pathogen isolates and BV-BRC metadata.
   - Applies QC filters.
   - Parses AMR genotype strings into binary labels.
   - Builds strict temporal and geographic splits.

2. **Baselines**
   - Logistic Regression
   - Random Forest
   - Gradient Boosting

3. **Graph construction**
   - Heterogeneous graph with isolates, genes, antibiotics, metadata, and weak HGT edges.

4. **GNN training**
   - R-GCN encoder
   - Time2Vec module
   - GBM output heads
   - HGT auxiliary head
   - Risk scoring and uncertainty outputs

5. **GPU production model**
   - PyTorch Geometric implementation
   - Multi-task learning
   - Monte Carlo dropout uncertainty

## Repository structure

```text
amr-forecaster/
├── configs/
│   └── pipeline_config.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
├── manuscript/
│   └── manuscript_draft.md
├── src/
│   ├── preprocess.py
│   ├── baselines.py
│   ├── build_graph.py
│   ├── train_gnn.py
│   └── model_pyg.py
├── Snakefile
└── README.md
```

## Data sources

### Source 1: NCBI Pathogen
- URL: [NCBI Pathogen](https://www.ncbi.nlm.nih.gov/pathogens/)
- Filter: Organism = *Klebsiella pneumoniae*
- Required fields: isolates, AMR genotype strings, accession metadata

### Source 2: BV-BRC
- URL: [BV-BRC](https://www.bv-brc.org/)
- Filter: Species = *Klebsiella pneumoniae*, Genome Quality = Good
- Required fields: genome metadata, BioSample accession, quality metrics

### Other reference databases
- [CARD](https://card.mcmaster.ca/download)
- [PlasmidFinder](https://cge.food.dtu.dk/services/PlasmidFinder/)
- [ABRicate](https://github.com/tseemann/abricate)

## Installation

### CPU version
```bash
pip install pandas>=2.0 numpy>=1.24 scipy>=1.10 scikit-learn>=1.3 networkx>=3.0 pyyaml>=6.0 snakemake>=7.0
```

### GPU version
```bash
pip install torch>=2.0 xgboost>=2.0 mlflow>=2.0
pip install torch-geometric
```

If you need CUDA-specific PyTorch wheels, install the matching build from the official PyTorch instructions.

## Quick start

```bash
git clone <repo>
cd amr-forecaster

pip install -r requirements.txt

# Copy raw data
cp isolates.csv data/raw/
cp BVBRC_genome_3_.csv data/raw/

# Run the full pipeline
snakemake --cores 4 --configfile configs/pipeline_config.yaml
```

This runs:

1. preprocess
2. baselines
3. graph build
4. GNN training
5. validation

## Outputs

### Preprocessing
- `data/processed/merged_kp.csv`
- `data/processed/feature_matrix.csv`
- `data/splits/train.csv`
- `data/splits/val.csv`
- `data/splits/test.csv`
- `data/splits/geo_holdout.csv`
- `data/splits/lineage_holdout.csv`

### Baselines
- `data/processed/baseline_results.csv`

### Graph
- `data/processed/graphs/hetero_graph.json`
- `data/processed/graphs/edge_stats.csv`
- `data/processed/graphs/node_id_maps.json`

### GNN
- `data/processed/gnn_results.csv`
- `data/processed/risk_report_val.csv`
- `data/processed/ablation_table.csv`
- `data/processed/calibration_task2.csv`
- `data/processed/year_by_year_auroc.csv`

## Known limitations

- Lineage holdout must use truly unseen STs; ST258/ST11 are not valid generalization evidence if seen in training.
- HGT labels are weak supervision based on epidemiological proximity, not experimentally confirmed plasmid transfer.
- Some geographic holdouts are underpowered.
- The current pipeline is gene-family-level; unitig features are planned for the next version.
- Task 2 is mildly overconfident in the mid-range and should be calibrated before deployment.

## How to cite

If you use this repository, please cite:

```bibtex
@article{amr-forecaster-2025,
  title={Temporal heterogeneous graph learning for forecasting antimicrobial resistance acquisition and HGT-driven dissemination},
  author={[Authors]},
  journal={[Journal TBD]},
  year={2026}
}
```

## Contact

Project maintained by **Syed Mashhud**.

For questions, issues, or collaboration, open a GitHub issue or contact via your preferred profile.