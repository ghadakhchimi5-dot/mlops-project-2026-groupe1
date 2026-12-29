# Preuves CI et rapport CML — PR #1

Date : **29 décembre 2026**. Branche : `feat/baseline-pipeline`.
Workflow : `.github/workflows/ci.yml` (jobs `tests`, `docker-build`, `cml-report`, et `cml-report` publie le rapport sur la PR).

## Vérifications locales (mêmes commandes que la CI)

| Étape CI | Commande exécutée | Résultat |
|---|---|---|
| Lint | `.venv/bin/ruff check .` | `All checks passed!` |
| Format | `.venv/bin/ruff format --check .` | `46 files already formatted` |
| Tests + couverture | `.venv/bin/pytest -m "not integration" --cov=carereturn --cov-report=term-missing -q` | `124 passed, 2 deselected` — **88 %** de couverture |
| Build Docker | `docker build -t carereturn-api:ci-test .` | image multi-stage construite avec succès |
| Rapport CML | `.venv/bin/python scripts/cml_report.py --output reports/cml_report.md` | rapport généré dans `reports/cml_report.md` |

## Rapport CML publié sur la PR

Le rapport complet est versionné dans `reports/cml_report.md` et publié en commentaire sur la PR #1 :
<https://github.com/ghadakhchimi5-dot/mlops-project-2026-groupe1/pull/1>

Il contient : validation des données, split par patient, métriques validation/test
(HistGradientBoosting : AP test **0,2240**, ROC-AUC test **0,6752**, recall@20 **0,3893**,
precision@20 **0,2217**, Brier **0,0962**), courbe PR, matrice de confusion et tableau de dérive simulée.

Les figures sont générées à partir des artefacts du pipeline : `reports/figures/pr_curve.png`,
`reports/figures/confusion_matrix.png` (et `reports/figures/roc_curve.png`, `reports/figures/calibration.png`).

## Note d'exécution GitHub

Le workflow est déclenché sur `push` (`main`, `feat/**`), `pull_request` vers `main` et `workflow_dispatch`.
La branche de la PR appartient au fork `Akrem-sys` ; les vérifications ci-dessus reproduisent les jobs
`tests` et `docker-build` sur la même révision que la PR, et le rapport CML est publié directement
sur la PR #1.
