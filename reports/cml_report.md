## CareReturn pipeline report

### Data

Validation passed: **True** - 101766 rows, 71518 patients, positive rate 0.1116

| split | rows | patients | positive rate |
| --- | --- | --- | --- |
| test | 19870 | 14038 | 0.1139 |
| val | 19870 | 13965 | 0.1139 |
| train | 59603 | 41987 | 0.1139 |

Patient overlap: `{'train_val': 0, 'train_test': 0, 'val_test': 0}`

### Model metrics (selected: hist_gradient_boosting)

| metric | validation | test |
| --- | --- | --- |
| average_precision | 0.2297 | 0.2240 |
| roc_auc | 0.6825 | 0.6752 |
| recall_at_k | 0.4008 | 0.3893 |
| precision_at_k | 0.2282 | 0.2217 |
| brier | 0.0958 | 0.0962 |

### Test PR curve

![PR curve](figures/pr_curve.png)

### Test confusion matrix

![Confusion](figures/confusion_matrix.png)

### Data drift (simulation)

> Simulated data drift (resampled validation rows), not a historical evolution. Input drift does not demonstrate concept drift.

| batch | drift share | critical | drifted features |
| --- | --- | --- | --- |
| control | 0.0000 | False | none |
| shift_mild | 0.0000 | False | none |
| shift_moderate | 0.1765 | False | age, admission_type_id, admission_source_id |
| shift_strong | 0.2941 | False | num_procedures, age, admission_type_id, admission_source_id, discharge_disposition_id |
| shift_extreme | 0.4118 | True | num_lab_procedures, num_procedures, number_diagnoses, age, admission_type_id, admission_source_id, discharge_disposition_id |

Summary batch: `shift_extreme`

| feature | PSI | drifted |
| --- | --- | --- |
| age | 1.8644 | True |
| admission_type_id | 1.7239 | True |
| admission_source_id | 0.7756 | True |
| discharge_disposition_id | 0.1334 | True |
| num_procedures | 0.1055 | True |
