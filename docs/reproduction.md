# Manuscript reproduction entry points

Raw data and generated result directories are not versioned. The `main` branch
maintains the core `spagraph` library and the four clean tumor case-study
runners under [`examples/`](../examples/). All manuscript benchmark scripts,
baselines, ablations, statistical audit scripts, and historical figure recipes
are archived intact in the
[`paper-reproduction-20261127`](https://github.com/KuangQuanS/Spagraph/tree/paper-reproduction-20261127)
and [`v1.0.0`](https://github.com/KuangQuanS/Spagraph/tree/v1.0.0) tags.

## Tumor case studies (Figures 3–6, on `main`)

Standalone Stage 1–3 runners using only the public Spagraph API and the
current manuscript-aligned parameters (including Stage 3 seeds `11, 23, 42, 67, 101`):

- [`examples/cscc/`](../examples/cscc/) — GSE144236 + GSE144239 P2 (cSCC; includes `download.py` for compact `v1.0.0` release inputs)
- [`examples/tnbc/`](../examples/tnbc/) — CID44971 (basal-like TNBC)
- [`examples/dcis/`](../examples/dcis/) — GSE243275 (DCIS)
- [`examples/hgsoc/`](../examples/hgsoc/) — GSE211956 P3 (HGSOC)

To reproduce Stage 3 directly from the exact manuscript Stage 2 deconvolution
outputs (`*_composition.csv` and `*_spot_cell_expr.csv.gz`), download the
archived files from
[Hugging Face (`kmmuleelab/Spagraph-case-deconvolution`)](https://huggingface.co/datasets/kmmuleelab/Spagraph-case-deconvolution).

## Archived benchmark, baseline, and statistical scripts (`paper-reproduction-20261127`)

- **Deconvolution benchmarks (Figures 2 and S1):**
  - Per-dataset PCC, SSIM, RMSE, JSD evaluation and paired Spagraph/RCTD Wilcoxon test: [`evaluate/scripts/deconv/`](https://github.com/KuangQuanS/Spagraph/tree/paper-reproduction-20261127/evaluate/scripts/deconv)
  - Simulated datasets (`Data1`–`Data32`) and STARmap/seqFISH+ notebooks: [`run_notebook/`](https://github.com/KuangQuanS/Spagraph/tree/paper-reproduction-20261127/run_notebook)
- **SCC baselines, ablations, and Figure 3e statistics (Figure 3):**
  - Stage 3 ablations (`gse144240_ablation/`) and CellChat/COMMOT/Giotto spatial CCC baselines: [`run_notebook/`](https://github.com/KuangQuanS/Spagraph/tree/paper-reproduction-20261127/run_notebook)
  - Figure 3e LR-pair Mann–Whitney U + Holm statistics: [`evaluate/scripts/cc_com/figure3e_lr_pair_statistics.py`](https://github.com/KuangQuanS/Spagraph/blob/paper-reproduction-20261127/evaluate/scripts/cc_com/figure3e_lr_pair_statistics.py) and [`scripts/summarize_communication_focality.py`](https://github.com/KuangQuanS/Spagraph/blob/paper-reproduction-20261127/scripts/summarize_communication_focality.py)
- **Semisynthetic and synthetic LR benchmarks (Figure S2):**
  - Per-seed runners and multi-seed summary scripts: [`scripts/`](https://github.com/KuangQuanS/Spagraph/tree/paper-reproduction-20261127/scripts) (reusable logic remains in [`spagraph/analysis/`](../spagraph/analysis/))
- **Visium HD CRC check (Figure S3):**
  - LR coverage, 128-µm aggregation, and P1/P2/P5 Stage 3 runs: [`run_notebook/gse280315_visiumhd_crc/`](https://github.com/KuangQuanS/Spagraph/tree/paper-reproduction-20261127/run_notebook/gse280315_visiumhd_crc)

## Configurable LR consensus ranking

The default attention weight is `1.0`, with the original aggregation and
filenames. The [README example](../README.md#configurable-stage-3-consensus)
shows how to evaluate different weights on the same saved per-seed
`lr_pair_statistics.csv` files.

### Matched rankings from the same five runs

This exploratory reanalysis reused five saved runs (seeds 11, 23, 42, 67 and
101) for each section. The LR database and eligible candidate set were fixed
across weights within each section. Eligibility required at least 10 unique
supporting edges in every run. Each score averages the within-run weighted
percentiles. Rank 1 indicates highest priority. The submitted cSCC analysis
in Figure 3c used 164 eligible pairs. This reanalysis used 165 eligible pairs
after adding MMP9–LRP1 to the candidate database.

| Section | Eligible pairs | LR pair | 1.0 (attention-only) | 0.75 | 0.5 | 0.25 | 0.0 (support-only) |
|---|---:|---|---:|---:|---:|---:|---:|
| cSCC | 165 | TNC–SDC1 | 14 | 1 | 7 | 35 | 46 |
| HGSOC | 242 | THBS2–CD47 | 9 | 3 | 5 | 22 | 59 |
| HGSOC | 242 | CXCL12–CXCR4 | 41 | 6 | 3 | 7 | 25 |
| DCIS | 428 | CDH5–CDH5 | 46 | 7 | 8 | 24 | 58 |
| DCIS | 428 | CCL21–CCR7 | 24 | 10 | 23 | 76 | 127 |
| TNBC | 267 | CLEC2D–KLRB1 | 2 | 1 | 5 | 36 | 77 |
| TNBC | 267 | CXCL12–CXCR4 | 183 | 144 | 80 | 33 | 19 |

### Leave-one-seed-out stability

Range of Top-10 Jaccard overlaps between the five-run consensus and each
four-run omission (fixed five-run eligible candidate set, ties included):

| Section | 1.0 (attention-only) | 0.75 | 0.5 | 0.25 | 0.0 (support-only) |
|---|---:|---:|---:|---:|---:|
| cSCC | 0.750–1.000 | 1.000–1.000 | 0.500–0.909 | 0.833–1.000 | 1.000–1.000 |
| HGSOC | 0.750–1.000 | 0.818–1.000 | 0.818–1.000 | 1.000–1.000 | 1.000–1.000 |
| DCIS | 0.667–1.000 | 0.667–0.818 | 0.818–1.000 | 0.818–1.000 | 1.000–1.000 |
| TNBC | 0.429–1.000 | 0.538–1.000 | 0.538–1.000 | 0.538–1.000 | 1.000–1.000 |

Supporting-edge counts were fixed across training seeds in these graphs, so
the support-only rankings were identical across seed omissions. The overlap
measures sensitivity to omitting a training seed.

### Common-set comparisons

For HGSOC, 18 of the 50 stromal-to-tumor pairs inferred from two long-term
survivor samples were rankable in the 233-pair set shared by Spagraph,
CellChat and COMMOT. Each ranking used the same 233 candidates. Cutoffs
include ties at ranks 11, 23 and 46. The reference comes from
[Ferri-Borgogno et al., Supplementary Fig. 8](https://doi.org/10.1158/0008-5472.CAN-22-1821).

| Ranking | Top 5% | Top 10% | Top 20% |
|---|---:|---:|---:|
| Spagraph (`1.0`) | 2/18 | 3/18 | 6/18 |
| Spagraph (`0.75`) | 4/18 | 9/18 | 10/18 |
| Spagraph (`0.5`) | 6/18 | 9/18 | 14/18 |
| Spagraph (`0.25`) | 5/18 | 7/18 | 13/18 |
| Spagraph (`0.0`) | 2/18 | 6/18 | 12/18 |
| CellChat | 2/18 | 6/18 | 10/18 |
| COMMOT | 1/18 | 2/18 | 10/18 |

Within the 257-pair TNBC common set, Spagraph w075 ranked CLEC2D–KLRB1 first,
while CXCL12–CXCR4 ranked 138th with Spagraph w075, 16th with CellChat and 7th
with COMMOT.
