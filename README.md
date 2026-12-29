# mlops-project-2026-groupe1

CareReturn — Prédiction du risque de réadmission hospitalière (< 30 jours) des patients diabétiques.
Voir [SYNOPSIS.md](SYNOPSIS.md) pour le cadrage.

Données : *Diabetes 130-US Hospitals for Years 1999–2008*, UCI, CC BY 4.0 — https://doi.org/10.24432/C5230J

## Démarrage

```bash
poetry install                      # Python 3.11
poetry run pre-commit install
poetry run python -m carereturn.orchestration.ingest   # zip UCI + contrôle MD5 (fallback sans remote)
poetry run dvc pull                 # cache local vide : récupère les données depuis le remote S3
poetry run dvc repro                # validate → prepare → split → train → evaluate
poetry run dvc metrics show
```

## Remote DVC partagé

Le cache DVC est stocké sur S3 dans `s3://carereturn-dvc-groupe1-2026` (région `eu-west-3`), déclaré dans `.dvc/config` (remote `storage`, par défaut). Les données suivies par DVC (brut UCI, cohorte, splits, modèle) y sont poussées ; les identifiants AWS restent hors de Git (`AWS_PROFILE`, variables d'environnement ou `aws configure`).

```bash
poetry run dvc remote list             # storage  s3://carereturn-dvc-groupe1-2026 (default)
poetry run dvc push                    # publie les sorties suivies
poetry run dvc pull                    # récupère le cache sur une autre machine
```

Vérifié le 29/12/2026 : 8 fichiers poussés (données brutes, `cohort.parquet`, splits et modèle).

MLflow (tracking + registry, backend SQLite local) :

```bash
poetry run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## API

```bash
OMP_NUM_THREADS=1 poetry run uvicorn carereturn.api.main:app --port 8000   # ou : docker compose up --build
curl localhost:8000/health
```

**Interface web** (en français) : http://localhost:8000/ pour classer une liste de séjours (CSV) ou en évaluer un seul.
Sources dans `src/carereturn/api/static/`.

Endpoints : `GET /health`, `GET /metrics` (Prometheus), `POST /predict`, `POST /predict/batch` (≤ 1000 séjours). Documentation OpenAPI sur `/docs`.

Les 17 variables de la synopsis sont obligatoires ; diagnostics, spécialité et médicaments sont optionnels.
`MODEL_SOURCE=registry` (avec `MLFLOW_TRACKING_URI`) sert l'alias `champion` du Registry au lieu des fichiers `models/`.

## Résultats (test, 19 870 séjours)

| Métrique | Baseline (Random Forest) | Actuel (HistGradientBoosting calibré, historique patient) | Cible |
|---|---|---|---|
| Average Precision | 0,206 | 0,224 | > 0,114 (prévalence) : atteinte |
| ROC-AUC | 0,660 | 0,675 | ≥ 0,70 : **non atteinte** |
| Recall@20 % | 0,370 | 0,389 | ≥ 0,40 : **non atteinte** |
| Brier | 0,213 | 0,096 | — |

Modèle et seuil sont choisis sur la validation (et une CV groupée par patient sur train + validation).
Le test a été lu pour trois modèles successifs : les petits écarts sont à prendre avec prudence.
Le meilleur résultat obtenu en CV est d'environ 0,683 (ROC-AUC) et 0,405 (recall@20 %).

**Historique patient.** 8 variables décrivent les séjours antérieurs du même patient, sans leurs labels.
Le jeu de données n'a pas de dates : l'ordre de `encounter_id` est **supposé** chronologique.
Dans l'API, ces champs sont optionnels (`prior_encounters=0` seulement si l'on sait qu'il n'y a aucun séjour antérieur).
Avec les seules 17 variables obligatoires, le modèle est plus faible et, en validation, signale environ 25 % des séjours au lieu de 20 %.

## Déploiement Blue/Green

```bash
docker compose -f deploy/docker-compose.yml build
deploy/switch.sh up          # proxy :8000, Prometheus :9090
deploy/switch.sh green       # recrée la couleur inactive, la contrôle, puis bascule
deploy/switch.sh rollback
deploy/switch.sh down
python scripts/benchmark_latency.py --url http://127.0.0.1:8000   # cible p95 < 200 ms
```

Mode Registry : voir `deploy/compose.registry.yml`.

## Dérive (simulation)

```bash
poetry run python -m carereturn.monitoring.simulate   # rapport Evidently : reports/drift_report.html
```

Il s'agit d'une dérive **simulée** des entrées (rééchantillonnage de la validation), pas d'un concept drift.
Réglages dans `monitoring.yaml` ; `summary_batch` choisit le lot exposé à Prometheus
(`shift_extreme`, volontairement irréaliste, pour déclencher l'alerte critique).

## Orchestration Prefect

```bash
poetry run python -m carereturn.orchestration.flow              # pipeline complet + promotion contrôlée
poetry run prefect server start                                 # terminal séparé
export PREFECT_API_URL=http://127.0.0.1:4200/api
poetry run prefect work-pool create carereturn-pool --type process
poetry run prefect deploy --all
poetry run prefect worker start --pool carereturn-pool
poetry run prefect deployment run carereturn-retraining/approved-retraining   # approbation dans l'UI
```

Seul le flow Prefect applique les seuils de promotion et la comparaison au champion.
`dvc repro` déplace l'alias `champion` dès que le modèle bat la baseline Dummy.

Répétition complète réalisée dans l'UI Prefect locale le 29/12/2026 : run planifié `weekly-training` et
réentraînement `approved-retraining` avec approbation humaine (voir `docs/PREFECT_REHEARSAL.md`).

## Revue et soutenance

- Revue de code par workstream : `docs/REVIEWS.md` (Ghada KHCHIMI, Wissem ZAOUGA, Akrem ELOUER).
- Preuves CI et rapport CML : `docs/CI_EVIDENCE.md`, `reports/cml_report.md`.
- Préparation de la soutenance (pipeline, cibles manquées, hypothèse historique) : `presentation/DEFENSE_PREP.md`.

## Structure

| Chemin | Contenu |
|---|---|
| `src/carereturn/config.py` | Chemins, schéma des variables, constantes partagées |
| `src/carereturn/data/` | Lecture, validation, cohorte, séparation par patient |
| `src/carereturn/models/` | Prétraitement, métriques (AP, recall@k), entraînement, évaluation, MLflow |
| `src/carereturn/api/` | Service FastAPI |
| `src/carereturn/monitoring/`, `monitoring.yaml` | Simulation et détection de dérive, seuils de promotion |
| `src/carereturn/orchestration/`, `prefect.yaml` | Flows Prefect |
| `deploy/` | Blue/Green, nginx, Prometheus et alertes |
| `dvc.yaml`, `params.yaml` | Pipeline et paramètres |
| `.github/workflows/ci.yml` | Lint, tests, build Docker, rapport CML sur les PR |
| `.github/CODEOWNERS` | Revue par périmètre (Ghada, Wissem, Akrem) |
| `docs/REVIEWS.md`, `docs/PREFECT_REHEARSAL.md` | Revue d'équipe et preuves de répétition Prefect |

## Tests

```bash
poetry run ruff check . && poetry run pytest
```
