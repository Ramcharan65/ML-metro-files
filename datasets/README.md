# datasets/

Place the four csv files in this folder. They are **not** stored in Git (several are larger than GitHub's 100 MB file limit; `.gitignore` excludes them).

| File | Used by | Where to get it |
|---|---|---|
| `dataset_train.csv` (MetroPT-1) | both scripts | [Zenodo record 7766691](https://zenodo.org/record/7766691) (CC BY 4.0) |
| `MetroPT2.csv` (MetroPT-2) | both scripts | [Zenodo record 7766691](https://zenodo.org/record/7766691) (CC BY 4.0) |
| `MetroPT3(AirCompressor).csv` (MetroPT-3) | `train_two_test_third.py` | [UCI Machine Learning Repository, MetroPT-3](https://archive.ics.uci.edu/dataset/791/metropt%2B3%2Bdataset) (CC BY 4.0; the download is a zip containing this csv) |
| `MetroPT3_documented_failures_removed.csv` | `train_two_test_failures_removed.py` | [Google Drive](https://drive.google.com/drive/folders/1yQgNyAuA_f1oS7cMNft87Z2xMa-oGSsZ?usp=sharing) (project-specific file) |

`MetroPT3_documented_failures_removed.csv` is a project-specific file: the original MetroPT-3 csv with the rows inside the four documented failure
windows removed (about 29,960 rows, in 8 contiguous blocks; a few short fragments of the windows remain, leaving 24 scorable failure minutes).
It is not an official MetroPT release.

Please cite the original dataset authors (Veloso et al., "The MetroPT dataset for predictive maintenance", Scientific Data, 2022) when using the data.
