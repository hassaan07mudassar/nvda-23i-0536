# DVC snapshots of data/nvda.csv (remote: dvc-storage/, committed)
| Version | Rows | md5 (DVC) |
|---|---|---|
| v1 (first 800 sessions, 2013-02-08..) | 800 | 8ec8df86857e5ea8eda0b7409326fe8c |
| v2 (full clean NVDA) | 1259 | 42b763422347afac23e5491c4f9b03a7 |
Commit `data/nvda.csv.dvc` once per version; `dvc checkout`/`dvc pull` restores either.
Fresh clone: `dvc pull` restores v2 (verified). For v1: `git checkout 190fc5b -- data/nvda.csv.dvc && dvc pull`.
