# Large Dataset Files (> 100 MiB GitHub File Limit)

GitHub rejects individual Git blobs larger than `100 MiB`. Every dataset file under `100 MiB` (`171` CSVs + `case14.m` + metadata) is stored directly in `dataset/` with its original filename. The remaining `8` files over `100 MiB` are stored here either gzip-compressed (`.csv.gz`) or split into `50 MiB` binary parts (`.part00`, `.part01`, ...) so that **100% of the local dataset corpus** is preserved in this repository.

## Stored Files & Checksums (SHA-256 of Restored Original Files)

| Original Path | Stored File(s) in `dataset/` | Original Size | Original SHA-256 |
|---|---|---:|---|
| `dataset/PJM.xlsx` | `PJM.xlsx.part00`..`part02` | `116,322,656 B` (`110.93 MiB`) | `d347e4c0499f8f97572e37b86c7457a875a9bc477f2a92eb8fe41e22f6dc8b3b` |
| `dataset/hai-21.03/train1.csv` | `hai-21.03/train1.csv.gz` (`29.24 MiB`) | `117,962,845 B` (`112.50 MiB`) | `aa2f54a179015e279fe9623eefab0fe67ed74e3926657a93b355c290baa1d5cb` |
| `dataset/hai-21.03/train2.csv` | `hai-21.03/train2.csv.gz` (`29.99 MiB`) | `123,395,361 B` (`117.68 MiB`) | `3f8f4652fc8762a0f7d1478e5596565e54f4e3f8d0838bb709953caa0142e3ed` |
| `dataset/hai-21.03/train3.csv` | `hai-21.03/train3.csv.gz` (`64.84 MiB`) | `261,779,190 B` (`249.65 MiB`) | `6849e7f41ad679bbf9afbbda2a14361a798e33d0a0a313a88334c6edbf4fb158` |
| `dataset/MachineLearningCSV/MachineLearningCVE/Tuesday-WorkingHours.pcap_ISCX.csv` | `...Tuesday-WorkingHours.pcap_ISCX.csv.gz` (`37.24 MiB`) | `135,078,995 B` (`128.82 MiB`) | `52b8692ae8c7d2ed04671fe2b98335693c0a92c7ab157d8c8b534d6523080851` |
| `dataset/MachineLearningCSV/MachineLearningCVE/Monday-WorkingHours.pcap_ISCX.csv` | `...Monday-WorkingHours.pcap_ISCX.csv.gz` (`50.46 MiB`) | `176,927,918 B` (`168.73 MiB`) | `852c4beb34eda186f32561fa79df7a0747e92e1a6535b01270820dd9ffe17f34` |
| `dataset/MachineLearningCSV/MachineLearningCVE/Wednesday-workingHours.pcap_ISCX.csv` | `...Wednesday-workingHours.pcap_ISCX.csv.gz` (`57.00 MiB`) | `225,166,395 B` (`214.74 MiB`) | `893c27dc968bf7a8adef1689f90be55ca4a4dc3088fb63d6ff247ac56856df2a` |
| `dataset/MachineLearningCSV.zip` | `MachineLearningCSV.zip.part00`..`part04` | `235,102,953 B` (`224.21 MiB`) | `c3f26274b36c837ccf28ffd2dbf4582941c30b3ee70a635c6e5b2f87c4727928` |

## Restore Exact Original Files After Cloning

Run from the repository root:

```bash
bash dataset/restore_large_datasets.sh
```
