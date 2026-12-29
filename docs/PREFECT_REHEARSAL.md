# Répétition Prefect — preuves d'exécution

Date de la répétition : **29 décembre 2026** (heure locale Tunis, CET).
Serveur local : `http://127.0.0.1:4200` — work pool `carereturn-pool`, worker `carereturn-worker`.

## Déploiements utilisés

| Déploiement | Flow | ID | Déclencheur |
|---|---|---|---|
| `carereturn-training/weekly-training` | `carereturn-training` | `72aee75a-9465-4d79-a882-0ffce0022533` | Cron `0 3 * * 1` (Africa/Tunis) |
| `carereturn-retraining/approved-retraining` | `carereturn-retraining` | `7436ff80-b29e-4eaf-86cf-1b86b4151b2b` | Manuel / alerte de dérive |

## 1. Run planifié `weekly-training` — terminé

- **Flow run :** `83dc3ea6-c2e2-4f53-8d61-0f75efb68185`
- **Nom :** « Weekly training rehearsal (scheduled deployment) »
- **Début :** `2026-12-29T09:02:39Z` — **Fin :** `2026-12-29T09:22:23Z` (19 min 45 s)
- **Paramètres :** `{"output_dir": "/tmp/carereturn-prefect-weekly"}`
- **État final :** `Completed`
- **Prochaine exécution planifiée dans l'UI :** `2027-01-04 03:00` (cron `0 3 * * 1`), visible en état `Scheduled`.
- **Décision de promotion :**

```json
{
  "promote": true,
  "checks": {
    "beats_dummy": true,
    "val_ap_lift": true,
    "val_recall_at_k": true,
    "test_ap_lift": true,
    "not_worse_than_champion": true
  },
  "champion_ap": null,
  "champion_status": "none",
  "candidate_version": "1",
  "model_version": "1"
}
```

Artefacts produits : `/tmp/carereturn-prefect-weekly/models/model.joblib`,
`models/model_meta.json`, `reports/promotion_decision.json`, `reports/test_metrics.json`.

## 2. Réentraînement `approved-retraining` — approbation humaine par Ghada KHCHIMI

- **Flow run :** `e32dd948-bfc1-44ed-9784-f3c21bb3b61b`
- **Nom :** « Approved retraining rehearsal (human approval) »
- **Début :** `2026-12-29T09:17:37Z` — **Fin :** `2026-12-29T09:38:25Z` (20 min 48 s)
- **Paramètres :** `{"output_dir": "/tmp/carereturn-prefect-retrain", "reason": "drift alert rehearsal"}`
- **État final :** `Completed`
- **Pause / reprise :** le flow s'est mis en pause pour validation humaine ; reprise avec
  `resume_flow_run(..., run_input={"approve": true, "approver": "Ghada KHCHIMI"})`.
- **Journal Prefect :** `Retraining approved by Ghada KHCHIMI` à `09:18:37Z`, puis
  `Finished in state Completed()`.
- **Sous-flow d'entraînement :** `0b346b57-3da5-4882-83a6-4a1b85ba2673` (`silver-beagle`), `Completed`
- **Décision de promotion :** identique au run planifié — `promote: true`, version `1`.

Artefacts produits : `/tmp/carereturn-prefect-retrain/models/model.joblib`,
`models/model_meta.json`, `reports/promotion_decision.json`.

## Captures d'écran

- Vue des runs terminés : `../presentation/images/prefect_runs.png`
- Run de réentraînement avec la ligne d'approbation de Ghada : `../presentation/images/prefect_retraining_approved.png`
- Détail du run de réentraînement : `../presentation/images/prefect_retraining_approval.png`
- Déploiement `weekly-training` : run planifié `Scheduled` au `2027-01-04 03:00` et répétition `Completed` : `../presentation/images/prefect_weekly_schedule.png`
