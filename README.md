# Fine-Tuning-Free Tool Calling with Bilge-9B-base: code and results

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25484231.svg)](https://doi.org/10.5281/zenodo.25484231)

This repository contains the code, recorded results and figures for the study of hybrid tool selection,
quantization (BF16, INT8, NF4) and decoding sensitivity in Turkish tool calling with a frozen
Bilge-9B-base model.

| Path | Contents | GPU |
|---|---|---|
| `02_results_and_figures.ipynb` | **Start here.** Checks every value reported in the manuscript against the recorded results, prints the tables and draws the eight figures. Saved with its outputs. | No |
| `01_experiments.ipynb` | Record of the original Colab run: the cells that produced the reported results, unchanged, with their original outputs, grouped by manuscript section. | NVIDIA L4 |
| `03_additional_experiments.ipynb` | Record of the Colab run of the penalty-matched baseline and the repetition-penalty sweep (1.05, 1.2), with its outputs. | NVIDIA L4 |
| `04_penalty_diagnostic.ipynb` | Record of the Colab run of the logit measurement and of the sweep at penalties 1.01 and 1.02, with its outputs. | NVIDIA L4 |
| `extra_analysis.py` | Reads `results/extra/`, checks every reported value of the additional experiments and writes `veri/s6`–`s8`. Standard library only. | No |
| `datasets/` | Synthetic Turkish datasets: `tool_selection/` (ten tools and a no-tool class; example pool, development and 330-request test split) and `tool_calling/` (550 items with JSON Schema 2020-12 parameter schemas, 220-request test split), with similarity and label-audit reports. | — |
| `results/` | Raw result records of every run reported in the manuscript (per-request predictions, latencies and statistics), including development runs and the A0–A10 ablations in `results/ablation/`. Intermediate checkpoint files are omitted. | — |
| `results/extra/` | Records of the additional NF4 experiments (see below). Summary files keep the Turkish keys printed during the runs. | — |
| `src/` | Frozen modules: `hybrid_agent_v1.py` (hybrid selector and call generation), `baseline_agent_v1.py`, `source_grounded_correction.py`, `expression_normalization.py`, `ablation_agent_v1.py`, `ablation_runner_v1.py`. | — |
| `configs/` | `final_architecture_config.json` (frozen architecture) and `ablation_protocol_v1.json` (A0–A10). | — |
| `veri/` | Inputs of the figures and tables: verification tables from the experiment reports, `figure_inputs_from_results.json` (with the SHA-256 of each source result file) and the `s6`–`s8` files of the additional experiments. | — |
| `draw.py`, `draw_ek.py` | Figure code (Figures 2, 3, 5, 6, 7 and 1, 4, 8). | — |
| `output/` | Figures in English (`*_EN`) and Turkish (`*_TR`) as PDF, SVG and PNG. | — |
| `fonts/` | DM Sans, DM Mono and Lora (SIL Open Font License). | — |

## Additional experiments (v1.1)

Three NF4 experiments were added after the main runs. The frozen source files were not edited; each variant is compiled
in memory from the frozen source with one text replacement, and every session first reproduced a sample of the recorded
responses exactly.

1. **Penalty-matched baseline.** The original baseline ran with the model's default repetition penalty (1.1). With the
   penalty set to 1.0 it selected the same tool on all 330 selection requests (234 correct) and returned 80 correct calls
   of 220 instead of 0; the hybrid pipeline returned 171 at the same penalty.
2. **Repetition-penalty sweep** in the hybrid pipeline (220 calling requests):

   | Penalty | First-attempt schema-valid | Final schema-valid | Correct calls | Tokens already in context |
   |---|---|---|---|---|
   | 1.0 | 173 | 220 | 171 | 90.7% |
   | 1.01 | 122 | 220 | 162 | 81.2% |
   | 1.02 | 65 | 219 | 112 | 72.5% |
   | 1.05 | 0 | 211 | 14 | 1.0% |
   | 1.1 (model default) | 0 | 214 | 14 | 0.9% |
   | 1.2 | 0 | 214 | 14 | 0.9% |

3. **Logit measurement.** Along the penalty-free generation path (10,275 steps) the chosen token has a median logit of 228
   and the vocabulary mean is about 200.5, so the logits carry a large common offset. The repetition penalty divides the
   logit of every token already in the context; at 1.05 this removes about 10.9 from the chosen token, more than its median
   lead of 8 over the best token absent from the context. Since 90.7% of the tokens of a correct call are already in the
   context, penalties of 1.05 and above effectively rule them out. Measured in NF4 on the prompts of this task.

## Reproducing the tables and figures

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace 02_results_and_figures.ipynb

The notebook runs `extra_analysis.py`, `draw.py` and `draw_ek.py` and needs no GPU.

## Model and environment

* Model: `BILGEM-AI/Bilge-9B-base` (gated on Hugging Face), revision `80a1afcddd45b33cebad7924d3233316d33dde88`.
  The model is not included in this repository.
* Recorded environment: NVIDIA L4, PyTorch 2.14.1+cu130, Transformers 5.24.1, Accelerate 1.16.0,
  bitsandbytes 0.50.2, LM Format Enforcer 0.11.3.
* The experiment notebooks (`01`, `03`, `04`) run in Google Colab with the project folder at
  `MyDrive/BILGE-Agent-Research/`. They were not re-executed for this release; code comments and printed
  messages are partly in Turkish, as written during the study.

Built with Bilge. Attribution and naming policy: https://bilge.gov.tr/license

This is independent research. It is not affiliated with, endorsed by or sponsored by TÜBİTAK or TÜBİTAK BİLGEM.

## License

Code: MIT (`LICENSE`). Datasets, results and figures: CC BY 4.0 (`DATA_LICENSE.md`).

## Citation

If you use this code or data, please cite the accompanying article (citation to be added on publication) and the archived release.
The DOI below represents all versions and resolves to the latest release. Release v1.1: 10.5281/zenodo.25576493; release v1.0: 10.5281/zenodo.25484232.

> Çıtak, A. C. (2026). turkish-tool-calling-bilge9b [Software]. Zenodo. https://doi.org/10.5281/zenodo.25484231
