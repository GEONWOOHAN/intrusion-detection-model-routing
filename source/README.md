# UNSW-NB15 intrusion detection with missing features

`official_test.py` implements the frozen final evaluation. `protocol.json` fixes the primary policy, comparators, seeds, and alert rule. `fit_setup.json` records the training checksum, package versions, and split fingerprints. The published CSVs are distributed separately by UNSW.

Python 3.13 was used. Install the pinned packages with `python -m pip install -r requirements.txt`. From this directory, run the following with the dataset files at the paths indicated. The output directory must be new. Preparation only reads training data. The evaluation stage uses locally generated checkpoints and writes per-seed, per-condition, and per-family results.

```text
python official_test.py prepare --train PATH_TO_UNSW_NB15_training-set.csv --out official_outputs
python official_test.py evaluate --test PATH_TO_UNSW_NB15_testing-set.csv --out official_outputs
```

The training file must be the 175,341-row release and match the checksum in `run.py`. The evaluated test file contains 82,332 flows (37,000 benign and 45,332 malicious). Two public mirrors supplied byte-identical contents after normalizing line endings. The original test bytes used here had SHA-256 `734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559`.

- UNSW dataset page: https://research.unsw.edu.au/projects/unsw-nb15-dataset
- Evaluated test copy: https://github.com/Nir-J/ML-Projects/blob/master/UNSW-Network_Packet_Classification/UNSW_NB15_testing-set.csv
- Cross-referenced copy: https://github.com/DSpike/Block_fed/blob/master/UNSW_NB15_testing-set.csv

The development audit uses the previously saved fit and calibration checkpoints and only reads the training CSV. It summarizes development errors by DNS, HTTP, other services, and exact matches of visible predictors with fit rows. Run it after preparation with:

```text
python audit_development.py --train PATH_TO_UNSW_NB15_training-set.csv --checkpoints official_outputs --out development_audit/by_seed.csv
```

Use decompose_service_mix.py with --holdout PATH_TO_UNSW_NB15_testing-set.csv, --development development_audit/by_seed.csv, --heldout-counts official_outputs/official_by_seed.csv, and --out development_audit/mix_decomposition.csv. It extracts the benign service proportions and combines them with saved error counts without scoring flows or recalibrating thresholds.

The remaining development scripts expect the original experiment directory structure. Some read intermediate outputs of earlier development runs. The ZIP contains the source and configuration. Dataset files, saved scores, and fitted checkpoints are stored separately.
