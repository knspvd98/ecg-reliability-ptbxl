# ECG Reliability on PTB-XL

A research pipeline and local workbench for evaluating multi-label classifiers on [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/). It measures discrimination, checks whether predicted probabilities are calibrated, and evaluates when a model should abstain. It also measures how signal perturbations change predictions and where models disagree.

## Research workbench

The workbench reads saved experiment runs and can use local checkpoints for live inference and signal perturbations. Start with the signal explorer to review a 12-lead record, measure intervals and amplitudes, or inspect signal quality.

[![Signal Explorer showing 12 ECG leads, baseline wander, and the record inspector](docs/screenshots/01_signal_explorer.png)](docs/screenshots/01_signal_explorer.png)

[Experiment Explorer](docs/screenshots/02_experiment_explorer.png) · [Reliability Analysis](docs/screenshots/03_reliability_analysis.png) · [Robustness Lab](docs/screenshots/04_robustness_lab.png) · [Explainability and Failure Analysis](docs/screenshots/05_explainability_failures.png)

The screenshots show a local run with synthetic ECG signals. Its metrics are for software verification only.

## Evaluation design

- The official patient-disjoint folds are used for training (1–8), validation (9), and testing (10). Calibrators and abstention thresholds are fit on validation data and evaluated on the held-out test fold.
- The benchmark includes XGBoost, SimpleCNN, ResNet1D, InceptionTime, TCN, and Transformer models. Patient-cluster bootstrap intervals support paired comparisons.
- Stress tests vary baseline wander, mains interference, muscle noise, electrode motion, lead dropout, and signal gain. The [MIT-BIH Noise Stress Test Database](https://physionet.org/content/nstdb/1.0.0/) informs the perturbation settings.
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

The published study used the original stage scripts. The experiment registry, extended evaluation, and workbench are later additions.

Dias Konyspayev, Batyrkhan Kuzenbayev, Nurlybay Abatov, and Dinara Alippayeva. “Reliability-Aware Artificial Intelligence for Multilabel Electrocardiogram Diagnosis.” *Scientific Journal of Astana IT University*, vol. 27, no. 3, pp. 66–78, 2026. [DOI](https://doi.org/10.37943/WWSQ922)

Code is available under the [MIT License](LICENSE). Datasets remain subject to their original terms.
