<p align="center">
  <img src="docs/assets/ecg-reliability-header.jpg" width="100%" alt="ECG Reliability — PTB-XL calibration, abstention, and robustness workbench">
</p>

<div align="center">
  <p><a href="#ptb-xl-results">Results</a> &nbsp;·&nbsp; <a href="#reproduce-the-lvh-experiment">Reproduce</a> &nbsp;·&nbsp; <a href="#research-workbench">Workbench</a> &nbsp;·&nbsp; <a href="#evaluation-design">Evaluation design</a> &nbsp;·&nbsp; <a href="#run-locally">Quick start</a> &nbsp;·&nbsp; <a href="#publication-and-license">Publication</a></p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python 3.10 or newer">
    <img src="https://img.shields.io/badge/PyTorch-a34e39?style=flat-square&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch">
    <a href="https://physionet.org/content/ptb-xl/1.0.3/"><img src="https://img.shields.io/badge/PTB--XL-1.0.3-596d93?style=flat-square" alt="PTB-XL 1.0.3"></a>
    <a href="https://doi.org/10.37943/WWSQ922"><img src="https://img.shields.io/badge/Paper-DOI-4b6e8c?style=flat-square&amp;logo=doi&amp;logoColor=white" alt="Published study DOI"></a>
  </p>
</div>

A research pipeline and local workbench for evaluating multi-label classifiers on [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/). It measures discrimination, checks whether predicted probabilities are calibrated, and evaluates when a model should abstain. It also measures how signal perturbations change predictions and where models disagree.

## PTB-XL results

The frozen ECGFounder model with 40 signal features (v2) achieved **0.7107 average precision** and **0.9482 AUROC** for the LVH label on fold 10. The test set contained 214 positives among 2,198 recordings. The model combines the normalized 500 Hz waveform with measurements from the original millivolt signal.

| Model | Fold 10 AP | Site 1 AP | Site 2 AP |
| --- | ---: | ---: | ---: |
| v2, frozen | **0.7107** | **0.7131** | **0.6527** |
| v4, balanced training | 0.6863 | 0.6709 | 0.6037 |
| v5, fine-tuned | 0.6836 | 0.6964 | 0.6276 |

Fine-tuning improved both site results over v4. V2 had the highest LVH average precision on all three slices. The two site evaluations cover 1,492 of the fold 10 records. LVH here is an ECG annotation. The separate EchoNext pilot measured wall thickness by echocardiography.

[Full v2 results](results/external_validation/v2.json) · [External cohorts and label definitions](results/external_validation/README.md) · [EchoNext pilot](results/external_validation/echonext_wall_thickness.json)

## Reproduce the LVH experiment

Set `PTB_ZIP` to the [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) archive and `BACKBONE` to the original [12-lead ECGFounder](https://github.com/PKUDigitalHealth/ECGFounder) checkpoint. The archive and weights require separate access. Run from the repository root with Python 3.10 or newer. Use a fresh directory outside the checkout because v2 automatically adds Ningbo records if it finds `ningbo_500hz.npz`.

```sh
python -m pip install -e .
DATA=$(mktemp -d)
python scripts/prepare_ptb500_bundle.py --zip "$PTB_ZIP" \
  --output "$DATA/ptbxl_500hz.npz"
python scripts/runpod_ecg_v2.py --checkpoint "$BACKBONE" \
  --ptbxl-zip "$PTB_ZIP" --data-dir "$DATA" --output-dir "$DATA/v2" --seed 42
```

The run trains three heads on 6,718 PTB-XL records. Compare the `v2_40` branch in the new report with the archived metrics. The script uses CUDA when available and otherwise runs on CPU. Results can vary across hardware and library versions.

```sh
python - "$DATA/v2/phase1_ecg_v2_report.json" <<'PY'
import json, sys
from pathlib import Path

for path in ("results/external_validation/v2.json", sys.argv[1]):
    report = json.loads(Path(path).read_text())
    print(path, "backbone SHA-256", report["checkpoint_sha256"])
    for cohort in ("fold10", "site1", "site2"):
        lvh = report["ptbxl"][cohort]["v2_40"]["LVH"]
        print(cohort, "AP", round(lvh["ap"], 4), "AUROC", round(lvh["auroc"], 4))
PY
```

## Research workbench

The workbench reads saved experiment runs and can use local checkpoints for live inference and signal perturbations. Start with the signal explorer to review a 12-lead record, measure intervals and amplitudes, or inspect signal quality.

[![Signal Explorer showing 12 ECG leads, baseline wander, and the record inspector](docs/screenshots/01_signal_explorer.png)](docs/screenshots/01_signal_explorer.png)

<table>
<tr>
<td width="50%"><a href="docs/screenshots/03_reliability_analysis.png"><img src="docs/screenshots/03_reliability_analysis.png" alt="Reliability workbench with calibration diagrams, selective risk and per-class metrics."></a><br><b>Reliability analysis</b><br><sub>Inspect calibration, class-level metrics and abstention policies.</sub></td>
<td width="50%"><a href="docs/screenshots/04_robustness_lab.png"><img src="docs/screenshots/04_robustness_lab.png" alt="Robustness laboratory comparing ECG models under signal perturbations."></a><br><b>Robustness lab</b><br><sub>Compare predictions as signal conditions change.</sub></td>
</tr>
</table>

[Experiment Explorer](docs/screenshots/02_experiment_explorer.png) · [Explainability and Failure Analysis](docs/screenshots/05_explainability_failures.png)

The screenshots show a local run with synthetic ECG signals. Its metrics are for software verification only.

## Evaluation design

- The official patient-disjoint folds are used for training (1–8), validation (9), and testing (10). Calibrators, abstention thresholds, and optional augmentation profiles (`scripts/17_sweep_augmentations.py`) are fit on validation data and evaluated on the held-out test fold. PTB-XL Plus is intentionally excluded from this benchmark.
- The benchmark includes XGBoost, SimpleCNN, ResNet1D, InceptionTime, TCN, and Transformer models. Patient-cluster bootstrap intervals support paired comparisons.
- Stress tests vary baseline wander, mains interference, muscle noise, electrode motion, single/random-1/2/3/grouped lead dropout, partial flatline, and signal gain (`0.9–1.1`). A narrow complete-missing-lead input gate (`zero_fraction >= 0.98`, `min_lead_std = 1e-6`, `max_missing_leads = 0`) routes complete missing/flat lead failures to abstention while leaving partial flatlines unflagged. The [MIT-BIH Noise Stress Test Database](https://physionet.org/content/nstdb/1.0.0/) informs the perturbation settings.
- Attribution tools include integrated gradients, gradient × input, and occlusion, with checks such as parameter randomization and deletion or insertion tests. Run manifests record configuration, data provenance, and artifact checksums.

Synthetic and bounded real-data runs are for verification. The full campaign uses the complete official PTB-XL folds. The optional external sanity check is limited to binary abnormal-versus-normal classification. Research use only. The models and workbench have no clinical validation.

## Run locally

From a repository checkout, use Python 3.10 or newer. This example generates a synthetic run without downloading PTB-XL.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

ecg-reliability run-suite --config configs/debug.yaml --tier synthetic_smoke --models simple_cnn
ecg-reliability list-runs
ecg-reliability workbench
```

Open [the local workbench](http://127.0.0.1:8501). Use `ecg-reliability inspect-run <run_id>` to read a run's provenance.

For PTB-XL, download v1.0.3 from PhysioNet under its own terms and set `PTBXL_ROOT` to the extracted directory. Run [`smoke_real_ptbxl.sh`](runpod/smoke_real_ptbxl.sh) for a bounded verification or [`claim_run_ptbxl.sh`](runpod/claim_run_ptbxl.sh) for the full GPU campaign. Use `ecg-reliability validate-cache --config configs/base.yaml` to check an existing signal cache against the preprocessing configuration.

The default 100 Hz records cannot resolve 60 Hz mains interference without aliasing. Use the 500 Hz records to study that interference. Disable per-lead normalization when evaluating sensitivity to absolute millivolt amplitudes.

## Publication and license

Full-precision tables, aggregate summaries, and SHA-256 checksums from the verified 2026-04-29 RTX A5000 PTB-XL claim run are archived under [`results/published_sj_aitu_2026/`](results/published_sj_aitu_2026/manifest.json) (see [`SHA256SUMS.txt`](results/published_sj_aitu_2026/SHA256SUMS.txt)). Raw waveform caches and row-level external predictions are omitted from git; trained checkpoints (`best.pt`, `model.pkl`), calibrators, and figure exports are packaged for GitHub Releases. The experiment registry, extended evaluation, and workbench build on top of the original stage pipeline.

Dias Konyspayev, Batyrkhan Kuzenbayev, Nurlybay Abatov, and Dinara Alippayeva. “Reliability-Aware Artificial Intelligence for Multilabel Electrocardiogram Diagnosis.” *Scientific Journal of Astana IT University*, vol. 27, no. 3, pp. 66–78, 2026. [DOI](https://doi.org/10.37943/WWSQ922)

Code is available under the [MIT License](LICENSE). Datasets remain subject to their original terms.
