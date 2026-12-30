# ECGFounder and voltage features

The [published PTB-XL study](../../README.md#publication-and-license) used a different protocol. This directory contains aggregate results from later 500 Hz experiments. The code requires local inputs and checkpoints.

## Cohorts and endpoints

The ECGFounder experiments use [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/). Training used folds 1–6 (6,718 records), and model selection used fold 7 (1,110 records). Patients from sites 1 and 2 were excluded from both. The evaluation slices overlap: 1,492 of the 2,198 fold 10 records also appear in one of the site evaluations. The scripts now check the archive against the bundle's ECG IDs, patient IDs, folds and sites before training.

The [arrhythmia dataset](https://physionet.org/content/ecg-arrhythmia/1.0.0/) supplies the Ningbo training records (JS10647–JS45551) and Shaoxing evaluation records (JS00001–JS10646) for v4 and v5. These ranges separate record names. The [Georgia cohort](https://physionet.org/content/challenge-2021/1.0.3/) uses 500 Hz recordings. External cohorts use SNOMED codes. PTB-XL uses SCP statements and diagnostic classes.

For MI_ISCHEMIA, PTB-XL includes MI or STTC. Georgia and Shaoxing use six specific codes. URGENT combines AFIB_AFL, MI_ISCHEMIA and CONDUCTION_BLOCK. These are annotation targets. The experiments did not measure emergency interventions or time to treatment.

## Results

- [v2](v2.json) used PTB-XL alone and compares normalized input alone with 28 and 40 signal features. [Georgia evaluation](v2_georgia.json) reports a separate run. The 40-feature head gave the highest LVH average precision on the three PTB-XL slices.
- [v3](v3.json) includes subgroup analyses. Its training directory was not restricted by record number, so it is excluded from the Shaoxing comparison.
- [v4](v4.json) used balanced sampling and a frozen backbone. Use the `v2_40` branch for comparison with [v5](v5.json), which updated the last two stages and fitted Platt calibrators on fold 7. Differences between reports have no paired confidence intervals.
- On Georgia, Abnormal AUROC was 0.9164 for v4 and 0.9249 for v5. The sample sizes differ (1,974 and 1,961 records). For MI_ISCHEMIA, v5 had AUROC 0.6547 and Brier score 0.2747. A constant prediction at the observed prevalence, 433/1,961, would have a Brier score of 0.1721.
- On Shaoxing, v5 LVH AUROC was 0.9575 and average precision was 0.0982. Only 15 of 10,246 records were positive.

## Wall thickness pilot

The [EchoNext pilot](echonext_wall_thickness.json) used a separate sample from [EchoNext 1.1.1](https://physionet.org/content/echonext/1.1.1/). The target was the larger of the septal and posterior wall measurements, in millimetres. Of 256 sampled test records, 226 were eligible. Adding relative lead amplitudes and global scale to age, sex and QRS duration changed mean absolute error from 1.714 to 1.672 mm. The paired difference was −0.042 mm (95% interval −0.167 to 0.082). The interval includes zero.

## Local runs

Use Python 3.10 or later. Keep recordings, checkpoints, caches and per-record outputs outside the repository. Obtain access to each dataset separately. The ECGFounder backbone is adapted from [PKUDigitalHealth/ECGFounder](https://github.com/PKUDigitalHealth/ECGFounder) under its [MIT license](../../ecg_reliability/models/ECGFounder-LICENSE.txt).

```sh
python -m pip install -e '.[research]'
python scripts/prepare_ptb500_bundle.py --zip "$PTB_ZIP" --output "$DATA/ptbxl_500hz.npz"
python scripts/runpod_ecg_v2.py --checkpoint "$BACKBONE" --ptbxl-zip "$PTB_ZIP" \
  --data-dir "$DATA" --output-dir "$OUT/v2" --seed 42
python scripts/runpod_ecg_v4.py --checkpoint "$BACKBONE" --ptbxl-zip "$PTB_ZIP" \
  --ptbxl-npz "$DATA/ptbxl_500hz.npz" --arrhythmia-dir "$ARRHYTHMIA" \
  --georgia-dir "$GEORGIA" --output-dir "$OUT/v4"
python scripts/runpod_ecg_v5_e2e.py --checkpoint "$BACKBONE" --ptbxl-zip "$PTB_ZIP" \
  --ptbxl-npz "$DATA/ptbxl_500hz.npz" --arrhythmia-dir "$ARRHYTHMIA" \
  --georgia-dir "$GEORGIA" --output-dir "$OUT/v5"
```

The bundle contains signals in integer microvolts. For the archived v2 configuration, keep the bundle directory free of optional Ningbo and external cohort files. Supply the original 12-lead ECGFounder checkpoint and separate WFDB roots for the arrhythmia and Georgia cohorts. v5 requires CUDA. Its output stores the head, two residual stages, feature scaling and calibration parameters. Replaying it requires the original backbone. The report records the SHA-256 digest of the fitted checkpoint.

The wall thickness script defaults to a larger sample than the pilot. Use the original normalization parameters and local EchoNext arrays for a new run.

```sh
python scripts/echonext_wall_thickness.py "$NORMALIZATION_JSON" "$OUT/wall_thickness.json" --local "$ECHONEXT"
```

Other scripts use the saved feature caches from their own experiments. The EchoNext Mini scripts require the upstream model code and weights. For remote access, install the PhysioNet client and authenticate in your own environment.
