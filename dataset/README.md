# Benchmark datasets

The 18 datasets used in the paper. The files are the exact copies used in the experiments;
their SHA-256 values are listed in `../SOURCE_MANIFEST_SHA256.json` and checked by
`final_runner.py` before every run. Do not edit, convert or rename these files.

Column roles (target, nominal attributes, identifier columns) are declared for each dataset
in `../FINAL_PROTOCOL.json`. Classes with fewer than five samples are removed before
cross-validation.

| Dataset | File | Source | Samples (raw / used) | Attributes | Classes (raw / used) |
|---|---|---|---|---|---|
| Heart | heart_disease.xlsx | UCI, Heart Disease (Cleveland) | 303 / 303 | 13 | 5 / 5 |
| Wine | winequality_white.xlsx | UCI, Wine Quality (white) | 4898 / 4898 | 11 | 7 / 7 |
| Dermatology | dermatology.xlsx | UCI, Dermatology | 366 / 366 | 34 | 6 / 6 |
| Statlog | statlog.xlsx | UCI, Statlog (Vehicle Silhouettes) | 846 / 846 | 18 | 4 / 4 |
| Leaf | leaf.xlsx | UCI, Leaf | 340 / 340 | 14 | 30 / 30 |
| Ecoli | ecoli.xlsx | UCI, Ecoli | 336 / 332 | 7 | 8 / 6 |
| Libras | LibrasMovement.xlsx | UCI, Libras Movement | 360 / 360 | 90 | 15 / 15 |
| SRBCT | SRBCT.csv | Khan et al. (2001), see below | 83 / 83 | 2308 | 4 / 4 |
| Hayes | hayes.xlsx | UCI, Hayes-Roth | 132 / 132 | 4 | 3 / 3 |
| Soybean | soybeanlarge.xlsx | UCI, Soybean (Large) | 290 / 290 | 35 | 15 / 15 |
| Abalone | abalone.xlsx | UCI, Abalone | 4177 / 4168 | 8 | 28 / 21 |
| Arrhythmia | Arrhythmia2.xlsx | UCI, Arrhythmia | 452 / 443 | 279 | 13 / 10 |
| CLL | CLL-SUB-111.mat | ASU feature selection repository | 111 / 111 | 11340 | 3 / 3 |
| Lymphoma | lymphoma.mat | ASU feature selection repository | 96 / 88 | 4026 | 9 / 6 |
| Landsat | landsatsatellite.xlsx | UCI, Statlog (Landsat Satellite) | 4435 / 4435 | 36 | 6 / 6 |
| Optical | optical_recognition.xlsx | UCI, Optical Recognition of Handwritten Digits | 5620 / 5620 | 64 | 10 / 10 |
| DryBean | Dry_Bean_Dataset.xlsx | UCI, Dry Bean | 13611 / 13611 | 16 | 7 / 7 |
| Epileptic | Epileptic_Seizure_Recognition.xlsx | UCI, Epileptic Seizure Recognition | 11500 / 11500 | 178 | 5 / 5 |

Attributes are counted after removal of identifier columns (Leaf `a`, Ecoli `SequenceName`,
Hayes `a`). Nominal attributes are one-hot encoded inside each outer training fold, so the
number of encoded columns can be larger (for example, Heart has 28 encoded columns).

## Sources and licences

* **UCI Machine Learning Repository**: D. Dua and C. Graff, UCI Machine Learning Repository,
  University of California, Irvine, School of Information and Computer Sciences, 2019,
  https://archive.ics.uci.edu/. Please cite the original donors listed on each dataset page
  and follow the licence stated there.
* **ASU feature selection repository** (CLL-SUB-111, lymphoma): J. Li, K. Cheng, S. Wang,
  F. Morstatter, R. P. Trevino, J. Tang, H. Liu, Feature selection: A data perspective,
  ACM Computing Surveys 50 (6) (2017) 94:1-94:45.
* **SRBCT**: J. Khan et al., Classification and diagnostic prediction of cancers using gene
  expression profiling and artificial neural networks, Nature Medicine 7 (6) (2001) 673-679,
  doi:10.1038/89044. `SRBCT.csv` was built from the matrix, class labels and gene names
  listed in `SRBCT_PROVENANCE.json` (download URLs and SHA-256 of each source file).

These data remain under the terms of their original sources and are not covered by the
MIT licence of the code.
