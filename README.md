# Fine-Tuning-Free Tool Calling with BİLGE-9B: code and results

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25484232.svg)](https://doi.org/10.5281/zenodo.25484232)

This repository contains the code, recorded results and figures for the study of hybrid tool selection,
quantization (BF16, INT8, NF4) and decoding sensitivity in Turkish tool calling with a frozen
BİLGE-9B base model.

| Path | Contents | GPU |
|---|---|---|
| `02_results_and_figures.ipynb` | **Start here.** Checks every value reported in the manuscript against the recorded results, prints the tables and draws the eight figures. Saved with its outputs. | No |
| `01_experiments.ipynb` | Record of the original Colab run: the cells that produced the reported results, unchanged, with their original outputs, grouped by manuscript section. | NVIDIA L4 |
| `datasets/` | Synthetic Turkish datasets: `tool_selection/` (ten tools and a no-tool class; example pool, development and 330-request test split) and `tool_calling/` (550 items with JSON Schema 2020-12 parameter schemas, 220-request test split), with similarity and label-audit reports. | — |
| `results/` | Raw result records of every run reported in the manuscript (per-request predictions, latencies and statistics), including development runs and the A0–A10 ablations in `results/ablation/`. Intermediate checkpoint files are omitted. | — |
| `src/` | Frozen modules: `hybrid_agent_v1.py` (hybrid selector and call generation), `baseline_agent_v1.py`, `source_grounded_correction.py`, `expression_normalization.py`, `ablation_agent_v1.py`, `ablation_runner_v1.py`. | — |
| `configs/` | `final_architecture_config.json` (frozen architecture) and `ablation_protocol_v1.json` (A0–A10). | — |
| `veri/` | Inputs of the figures: verification tables from the experiment reports and `figure_inputs_from_results.json`, which stores the SHA-256 of each source result file. | — |
| `draw.py`, `draw_ek.py` | Figure code (Figures 2, 3, 5, 6, 7 and 1, 4, 8). | — |
| `output/` | Figures in English (`*_EN`) and Turkish (`*_TR`) as PDF, SVG and PNG. | — |
| `fonts/` | DM Sans, DM Mono and Lora (SIL Open Font License). | — |

## Reproducing the tables and figures

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace 02_results_and_figures.ipynb

## Model and environment

* Model: `BILGEM-AI/Bilge-9B-base` (gated on Hugging Face), revision `80a1afcddd45b33cebad7924d3233316d33dde88`.
* Recorded environment: NVIDIA L4, PyTorch 2.14.1+cu130, Transformers 5.24.1, Accelerate 1.16.0,
  bitsandbytes 0.50.2, LM Format Enforcer 0.11.3.
* `01_experiments.ipynb` runs in Google Colab with the project folder at `MyDrive/BILGE-Agent-Research/`
  and `HF_TOKEN` in Colab Secrets. It was not re-executed for this release; code comments and printed
  messages are partly in Turkish, as written during the study.

## License

Code: MIT (`LICENSE`). Datasets, results and figures: CC BY 4.0 (`DATA_LICENSE.md`).

## Citation

If you use this code or data, please cite the accompanying article (citation to be added on publication) and the archived release:

> Çıtak, A. C. (2026). turkish-tool-calling-bilge9b (v1.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.25484232
