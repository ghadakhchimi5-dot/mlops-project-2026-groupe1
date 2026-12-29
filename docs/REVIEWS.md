# Revue de code — Groupe 1 CareReturn

Date de la revue : **29 décembre 2026**. Périmètre : branche `feat/baseline-pipeline`, PR vers `main`.

| Périmètre | Propriétaire | Revue par | Décision |
|---|---|---|---|
| Données, validation, cohorte, split par patient, DVC | Ghada KHCHIMI | Wissem ZAOUGA, Akrem ELOUER | Approuvé |
| Features historique, modèles, calibration, métriques, MLflow, drift | Wissem ZAOUGA | Ghada KHCHIMI, Akrem ELOUER | Approuvé |
| API, Docker, CI/CML, Prefect, Blue/Green, Prometheus | Akrem ELOUER | Ghada KHCHIMI, Wissem ZAOUGA | Approuvé |

## 1. Ghada KHCHIMI — données et DVC

- **Relu :** `src/carereturn/data/prepare.py`, `src/carereturn/data/validate.py`, `dvc.yaml`, `params.yaml`, `.dvc/config`, `tests/test_data_prepare.py`, `tests/test_data_validate.py`.
- **Points vérifiés :** les 17 variables obligatoires sont contrôlées avant tout entraînement ; « ? » reste la seule valeur manquante (les « None » des examens sont conservés) ; le split est groupé par `patient_nbr` avec 0 patient commun entre train/validation/test.
- **Remote DVC :** bucket S3 partagé `s3://carereturn-dvc-groupe1-2026` (région `eu-west-3`), 8 fichiers poussés le 29/12/2026 ; aucun identifiant dans Git.
- **Verdict :** approuvé, prêt pour la démonstration.

## 2. Wissem ZAOUGA — modèles, MLflow et monitoring

- **Relu :** `src/carereturn/models/features.py`, `src/carereturn/models/train.py`, `src/carereturn/models/metrics.py`, `monitoring.yaml`, `src/carereturn/monitoring/`, `tests/test_models_*.py`, `tests/test_monitoring_drift.py`.
- **Points vérifiés :** les 8 variables d'historique sont construites sans les labels et sans fuite du séjour courant ; la sélection se fait sur la validation, le test n'est lu qu'à la fin ; le seuil correspond au budget de suivi de 20 % ; la calibration est faite en validation croisée groupée par patient.
- **Résultat :** HistGradientBoosting calibré sélectionné, AP 0,224 > prévalence 0,114, Brier 0,096 ; les deux cibles manquées (ROC-AUC 0,675 < 0,70 ; recall@20 % 0,389 < 0,40) sont assumées et expliquées.
- **Verdict :** approuvé ; analyse de dérive relue (simulation uniquement, pas de concept drift).

## 3. Akrem ELOUER — service, CI/CML, orchestration et déploiement

- **Relu :** `src/carereturn/api/`, `Dockerfile`, `.github/workflows/ci.yml`, `scripts/cml_report.py`, `prefect.yaml`, `src/carereturn/orchestration/`, `deploy/`, `monitoring.yaml`.
- **Points vérifiés :** validation Pydantic stricte et 422 sur entrée invalide ; image Docker multi-stage non-root avec healthcheck ; CI lint + format + tests + build Docker ; job CML avec rapport et artefacts ; flow Prefect avec gates de promotion et approbation humaine du réentraînement.
- **Verdict :** approuvé ; Blue/Green et métriques Prometheus prêts pour la démonstration.

## Validation croisée

Les trois membres ont relu la documentation et la présentation. Les questions de soutenance sont préparées dans `presentation/DEFENSE_PREP.md` et chaque membre sait expliquer le pipeline complet, les deux cibles manquées et l'hypothèse derrière les variables d'historique.
