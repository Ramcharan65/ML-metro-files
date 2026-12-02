# Machine Learning-Based Railway Air Compressor Failure Detection

**Cross-dataset failure detection and robustness analysis using the MetroPT-1, MetroPT-2, and MetroPT-3 datasets.**

This repository contains two Python experiments:

1. **Main experiment — Leave-One-Dataset-Out (LODO) detection:** train a failure detector on two MetroPT datasets and evaluate it on the third, repeating the process for each dataset.
2. **Additional experiment — Failure-removed MetroPT-3 evaluation:** train on MetroPT-1 and MetroPT-2, then investigate alarms on a modified MetroPT-3 file from which most documented failure samples were removed, using a sensor-artifact gate (SACG).

> **Scope:** These scripts evaluate **failure detection** within documented failure windows, not validated 15–60-minute **early prediction** before a failure starts.

## Project objectives

- Detect air compressor failures from recorded sensor and operating-cycle patterns.
- Examine whether a model trained on two compressor datasets generalizes to another dataset.
- Measure false alarms and investigate behavior when documented failure samples are largely absent.
- Study the impact of potentially unreliable sensor channels on detection.

## Repository structure

```text
ML-metro-files/
├── README.md
├── requirements.txt
├── .gitignore
├── codes/
│   ├── train_two_test_third.py
│   └── train_two_test_third_failure_removed.py
└── datasets/                         # Local data; the csv files are NOT stored in Git (see datasets/README.md)
    ├── README.md
    ├── dataset_train.csv
    ├── MetroPT2.csv
    ├── MetroPT3(AirCompressor).csv
    └── MetroPT3_documented_failures_removed.csv
```

The dataset files in `datasets/` are **required locally** to reproduce the experiments but are **not included** in this repository (see `datasets/README.md`). Download them from:

- MetroPT-1 (`dataset_train.csv`) and MetroPT-2 (`MetroPT2.csv`): [Zenodo, record 7766691](https://zenodo.org/record/7766691) (CC BY 4.0)
- MetroPT-3 (`MetroPT3(AirCompressor).csv`): [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/791/metropt%2B3%2Bdataset) (CC BY 4.0)
- `MetroPT3_documented_failures_removed.csv` (project-specific file, original MetroPT-3 with the documented failure windows removed): [Google Drive](https://drive.google.com/drive/folders/1yQgNyAuA_f1oS7cMNft87Z2xMa-oGSsZ?usp=sharing)

The failures-removed file is a project-specific input, not an automatically generated output of either included script.

## Dataset overview

| Dataset | Input file | Nominal sampling interval | Documented failure events |
|---|---|---:|---:|
| MetroPT-1 | `dataset_train.csv` | 1 second | 3 |
| MetroPT-2 | `MetroPT2.csv` | 1 second | 2 |
| MetroPT-3 | `MetroPT3(AirCompressor).csv` | 10 seconds | 4 |
| Modified MetroPT-3 | `MetroPT3_documented_failures_removed.csv` | 10 seconds | Four original windows retained as references; most failure samples removed |

The nine documented events include air leaks and oil leaks. Event start/end timestamps are defined inside the scripts and converted to minute-level labels.

## Preprocessing and data cleaning

Both experiments follow the same core preprocessing approach:

1. **Read in chunks:** Process CSV files in chunks of one million rows to limit read-time memory use.
2. **Choose consistent sensor channels:** Retain six analog channels (`TP2`, `TP3`, `H1`, `DV_pressure`, `Oil_temperature`, `Motor_current`) and five digital/state channels (`COMP`, `DV_eletric`, `Towers`, `MPG`, `LPS`).
3. **Handle nonnumeric values:** Use `pd.to_numeric(..., errors="coerce")` so invalid values become missing (`NaN`).
4. **Aggregate to one minute:** For analog channels compute mean, standard deviation, minimum and maximum; compute average states for digital channels; and summarize compressor-cycle indicators.
5. **Align timestamps:** Reindex the summaries to a regular one-minute timeline.
6. **Avoid uncertain healthy labels:** Exclude the **24 hours before and after** each documented failure from the set labeled normal; retain minutes inside documented failure intervals as positives.
7. **Scale and clip features:** Compute median-based normalization using selected normal minutes, with robust scale safeguards, and clip selected normalized values to `[-10, 10]`.
8. **Filter incomplete examples:** Retain final minute records only when required features are present. Certain undefined compressor-cycle features are filled with zero before this filtering.

The main experiment excludes `Flowmeter`, `Pressure_switch`, `Oil_level`, and `Caudal_impulses` from its 88-feature input because of identified artifacts/constant behavior, and excludes `Reservoirs` because of inconsistent scale across datasets. The additional experiment examines four of these excluded channels separately.

**Missing-data note:** The scripts do not simply interpolate all missing timestamps or fill every missing reading with a global mean.

## Feature engineering

The **main detector uses 88 engineered features**:

| Group | Feature construction | Count |
|---|---|---:|
| Sensor/history features | 15 signals × (15-minute mean, 60-minute mean, 60-minute standard deviation, short-vs-long mean difference) | 60 |
| Compressor-cycle features | Eight operational indicators across 15-, 60-, and 180-minute windows, plus four short-vs-long differences | 28 |
| **Total** | | **88** |

Cycle indicators describe compressor transitions, motor starts, loaded running, pressure changes during loaded/off conditions, loaded motor current, and off-time fraction. Rolling input series are shifted by one minute so the features for a minute use earlier sensor measurements.

## Machine learning model

- **Algorithm:** Class-balanced, L2-regularized **Logistic Regression**, implemented with NumPy/Newton-style optimization.
- **Labels:** `0` = selected normal minute; `1` = minute inside a documented failure interval.
- **Class imbalance handling:** Retain all positive (failure) training minutes; sample every third normal training minute; apply higher class weights to positives.
- **Training normalization:** Calculate mean and standard deviation on the selected training rows, then standardize and clip model inputs.
- **Alarm calibration:** Smooth detector scores using a past-only five-minute moving average and determine score percentiles relative to normal data **before each documented test window**.
- **Default target false-alarm rate:** `alpha = 0.01` (1%). The measured test false-alarm rate can differ from this target.
- **Event detection rule:** Count a documented event as detected if it contains **at least 10 consecutive alarmed failure minutes**.

Metrics reported by the scripts include accuracy, precision, recall, F1-score, measured false-alarm rate, and the number of documented events detected. Event detection counts and minute-level recall are distinct metrics.

## Experiment 3 — Train on two datasets, test on the third

**Script:** `codes/train_two_test_third.py`

This is the **main project experiment**. It uses Leave-One-Dataset-Out (LODO) testing:

| Round | Training datasets | Held-out test dataset |
|---|---|---|
| 1 | MetroPT-1 + MetroPT-2 | MetroPT-3 |
| 2 | MetroPT-1 + MetroPT-3 | MetroPT-2 |
| 3 | MetroPT-2 + MetroPT-3 | MetroPT-1 |

In each round, the held-out dataset is excluded from **Logistic Regression model fitting**, and the model is evaluated against its documented failures. Across the three rounds, the evaluation covers all **nine** documented events.

**Why this evaluation?** It investigates cross-dataset generalization instead of assessing the model only on nearby samples from a single dataset.

**Results:** Run this script to obtain the final numeric metrics. Results depend on the local input files and code version; this README intentionally does not substitute results from other experiment versions for the final Experiment 3 output.

## Experiment 8 — Test on MetroPT-3 with documented failures removed

**Script:** `codes/train_two_test_third_failure_removed.py`

This follow-up experiment trains on **MetroPT-1 + MetroPT-2** and tests **only** on `MetroPT3_documented_failures_removed.csv`.

It extends the 88 consistent features with **eight additional features** from four artifact-sensitive channels (`Flowmeter`, `Pressure_switch`, `Oil_level`, `Caudal_impulses`), resulting in **96 input features**.

### SACG sensor-artifact gate

The script uses an unlabeled reference from the **first seven days** of each raw stream to characterize extreme multi-channel jumps and normal switching patterns. It identifies suspect episodes when enough unusual channels change together, applying the selected stricter episode-opening condition of **at least three quiet channels**. Within suspect episodes, values of the **eight additional features** are replaced by that dataset's mean for the corresponding features outside suspect episodes. This masking retains the remaining features and records.

### Observed Experiment 8 output (1% calibration target)

| Measure | Result |
|---|---:|
| MetroPT-1 + MetroPT-2 usable training minutes | 280,533 |
| Training failure minutes | 7,248 |
| Modified MetroPT-3 usable test minutes | 233,208 |
| Documented failure windows referenced | 4 |
| Scorable documented failure minutes still present | 24 |
| Healthy minutes evaluated **after** documented windows | 14,666 |
| Alarmed healthy minutes (false-alarm minutes) | **445** |
| **Measured false-alarm rate** | **3.03%** |
| Alarmed remaining failure minutes | 6 / 24 |
| Windows meeting the 10-consecutive-minute detection rule | 0 / 4 |
| Accuracy on evaluated minutes | 96.8% |

Per-window healthy-period outcomes:

| Window | Evaluated healthy minutes | False-alarm rate | Longest consecutive false-alarm run |
|---|---:|---:|---:|
| PT3_1 | 3,852 | 2.86% | 7 minutes |
| PT3_2 | 2,924 | 0.00% | 0 minutes |
| PT3_3 | 3,843 | 0.44% | 6 minutes |
| PT3_4 | 4,047 | 7.86% | **41 minutes** |

**Interpretation:** The observed false-alarm rate of 3.03% exceeds the 1% calibration target. The **445 false-alarm minutes are not 445 separate events**; consecutive alarmed minutes may form a single episode. In PT3_4, the longest consecutive false-alarm run lasted 41 minutes.

The **0/4 detected windows** result is not an ordinary failure-detection comparison: each remaining documented window contains only **six scorable failure minutes**, which cannot meet the **10-consecutive-minute** event-detection requirement. Likewise, the 96.8% accuracy is dominated by healthy minutes and does not establish high failure recall on the modified dataset.

## How to run

### Requirements

- Python 3.9 or newer
- `numpy`
- `pandas`
- Local copies of the four dataset CSV files listed above

From a terminal opened in the repository root:

```powershell
python -m pip install -r requirements.txt
```

### Set the dataset directory (Windows PowerShell)

By default the scripts read the csv files from the repository's `datasets` folder (found relative to the script), so no setting is needed if you keep that layout. To use another folder, set `METROPT_DIR`:

```powershell
$env:METROPT_DIR = "D:\path\to\your\csv\folder"
```

Optional: Set a separate work/cache directory. If omitted, the code creates `datasets/metropt_work/`.

```powershell
$env:METROPT_WORK = (Join-Path (Get-Location) "metropt_work")
```

### Run the main experiment

```powershell
python .\codes\train_two_test_third.py
```

### Run the additional experiment

```powershell
python .\codes\train_two_test_third_failure_removed.py
```

The scripts print their results to the terminal. Cached per-minute summaries and SACG scan results are generated automatically in the chosen work directory and can speed up subsequent runs.

**If you update an input CSV or the preprocessing logic, clear the corresponding old cache files** before rerunning, because the scripts reuse cached summaries when present.

## GitHub dataset size and reproducibility

The raw and modified CSV files are very large (some are over 1 GB). **GitHub blocks ordinary Git files larger than 100 MB**, so do not attempt to commit the datasets as normal Git files.

Recommended approach:

1. Upload the two Python scripts and this README to GitHub.
2. Keep the large dataset files in your local `datasets/` folder; download links are given in the dataset overview above and in `datasets/README.md`.
3. Provide the modified failures-removed file through the Google Drive link above, since it is not an official release.
4. Ignore local datasets, caches, and Python cache files with a `.gitignore` such as:

```gitignore
/datasets/*.csv
/metropt_work/
**/metropt_work/
**/sacg_cache/
__pycache__/
*.py[cod]
```

## Limitations

- The number of independent documented failure events is limited to **nine**.
- This is a **failure detection** study, not verified advance failure prediction.
- Some per-dataset feature scaling statistics are calculated before the held-out split, so the entire preprocessing pipeline is **not fully free of test-dataset information**.
- Per-event score calibration uses known pre-failure normal periods; translating this to an unsupervised real-time deployment needs additional design and validation.
- The Experiment 8 modified file still retains **24** scorable minutes inside the original documented failure windows.
- Experiment 8 feature masking uses non-suspect means from the full dataset, which is **not strictly causal**.
- High overall accuracy can be misleading when healthy minutes vastly outnumber failure minutes.
- False-alarm periods require sensor and maintenance evidence before they can be called previously unrecorded physical failures.

## Future work

- Verify all metrics with additional independent compressor datasets and events.
- Improve sensor-artifact handling, including single-channel changes.
- Quantify separate alarm **episodes**, durations, and temporal relationships to the original failure intervals.
- Reduce false alarms without sacrificing failure detection.
- Develop and separately validate **15–60-minute early-warning** capability.

## Tools and technologies

Python · NumPy · pandas · Time-series feature engineering · Logistic Regression · Leave-One-Dataset-Out validation · SACG sensor-artifact detection

---

**Project status:** Main cross-dataset detection and additional failure-removed dataset experiment implemented; further real-world validation is needed.
