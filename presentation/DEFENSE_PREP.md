# CareReturn — Préparation à la soutenance

**Groupe 1 — trinôme**
- **Ghada KHCHIMI** — ingestion, exploration, qualité des données, split par patient, DVC.
- **Wissem ZAOUGA** — prétraitement, modèles, métriques, MLflow Tracking/Registry, analyse de dérive.
- **Akrem ELOUER** — FastAPI, Docker, GitHub Actions/CML, Prefect, déploiement Blue/Green, observabilité.

---

## 1. Le pipeline en 90 secondes (à savoir expliquer par les trois)

`UCI Diabetes 130-US Hospitals` → **validation** (5 contrôles, 101 766 lignes, 71 518 patients) → **cohorte** (exclusion des décès/hospices, 99 343 séjours) → **split groupé par patient** 60/20/20 (59 603 / 19 870 / 19 870, 0 patient commun) → **entraînement** de 4 candidats (Dummy, régression logistique, Random Forest, HistGradientBoosting) avec recherche d'hyperparamètres sur la validation et calibration sigmoïde en validation croisée groupée par patient → **sélection sur la validation** (Average Precision, puis recall@20 %) → **évaluation unique sur le test gelé** → **MLflow** (paramètres, métriques, courbes, modèle, alias `champion`) → **API FastAPI** (`/health`, `/metrics`, `/predict`, `/predict/batch`) → **Docker** → **CI GitHub Actions + rapport CML** → **Prefect** (ingestion → validation → préparation → split → entraînement → évaluation → enregistrement, gates de promotion, approbation humaine) → **Blue/Green + Prometheus/Evidently**.

**Phrase de synthèse :** « Le pipeline est reproductible de bout en bout par `dvc repro` ; Prefect orchestre et applique les gates, MLflow trace et promeut le modèle, FastAPI le sert, et la CI vérifie chaque PR avec un rapport CML. »

- **Ghada** explique les données, la validation, le split par patient et le remote DVC.
- **Wissem** explique les features, les modèles, la calibration, les métriques et le drift.
- **Akrem** explique l'API, Docker, la CI/CML, Prefect et le Blue/Green.

---

## 2. Les deux cibles manquées (question certaine du jury)

Le modèle retenu est le **HistGradientBoosting calibré avec historique patient**.

| Métrique (test, 19 870 séjours) | Résultat | Cible | Statut |
|---|---|---|---|
| Average Precision | **0,224** | > 0,114 (prévalence) | ✅ atteinte |
| ROC-AUC | **0,675** | ≥ 0,70 | ❌ manquée |
| Recall@20 % | **0,389** | ≥ 0,40 | ❌ manquée |
| Brier | **0,096** | — | calibré |

**Réponse honnête à donner :**
- « Oui, deux cibles sont manquées sur le test : ROC-AUC 0,675 au lieu de 0,70 et recall@20 % 0,389 au lieu de 0,40. L'AP passe largement la prévalence (0,224 > 0,114), donc le modèle apporte un vrai signal, mais il reste insuffisant pour les deux autres cibles. »
- « Ce ne sont pas des chiffres choisis après coup : les hyperparamètres et le seuil sont choisis sur la validation ; le test est gelé et n'a été lu qu'à la fin. En validation le modèle atteint d'ailleurs 0,682 de ROC-AUC et 0,401 de recall@20 %, tout proche des cibles : l'écart test–validation est réel et on le dit. »
- « Pistes pour la prochaine itération : variables plus riches (diagnostics, médicaments, antécédents), pondération des classes, réglage fin du gradient boosting et calibration ; toujours optimisé sur la validation uniquement. »
- « Le seuil à 20 % vient du budget de suivi : on ne peut appeler qu'un cinquième des dossiers ; le recall@20 % mesure combien de réadmissions on attrape avec ce budget. »

**Responsables :** Wissem donne les chiffres et l'explication modèle ; Ghada rappelle le protocole de split sans fuite ; Akrem rappelle que le test n'est lu qu'à l'évaluation finale.

---

## 3. L'hypothèse derrière les variables d'historique

- Le jeu de données ne contient **aucune date** (ni date d'admission, ni date de sortie).
- Les 8 variables d'historique décrivent les séjours antérieurs du même patient **sans utiliser leurs labels** : nombre de séjours passés, moyenne des jours passés à l'hôpital, des actes, des médicaments, des passages aux urgences, etc.
- **Hypothèse :** l'ordre de `encounter_id` est supposé chronologique pour construire « les séjours précédents ». C'est une hypothèse raisonnable mais non vérifiable dans les données ; elle est écrite dans le README et dans le rapport.
- Le split est **groupé par patient** pour que le même patient ne soit jamais à la fois dans train et test ; sinon l'historique créerait une fuite.
- Dans l'API, ces champs sont **optionnels** : `prior_encounters=0` uniquement si l'on sait qu'il n'y a aucun séjour antérieur. Sans historique, le modèle est plus faible et alerte environ 25 % des séjours au lieu de 20 %.
- **Responsable :** Wissem pour l'hypothèse et l'implémentation ; Ghada pour le lien avec le split par patient ; Akrem pour l'option dans l'API.

---

## 4. Questions probables et réponses courtes

| Question | Réponse courte | Qui répond |
|---|---|---|
| Où sont les données et comment les récupérer ? | UCI CC BY 4.0, DOI 10.24432/C5230J ; DVC remote S3 `carereturn-dvc-groupe1-2026` (`dvc pull`), identifiants hors Git. | Ghada |
| Pourquoi un split groupé par patient ? | 23,5 % des patients ont plusieurs séjours ; un split aléatoire mettrait le même patient des deux côtés. | Ghada |
| Pourquoi la cible est-elle si déséquilibrée ? | Prévalence 11,2 % : un modèle qui prédit tout négatif a raison 89 % du temps ; d'où Average Precision et recall@20 %. | Ghada / Wissem |
| Pourquoi le test n'est-il pas utilisé pour choisir ? | Pour éviter l'optimisme et la fuite ; hyperparamètres et seuil sur la validation, test lu une fois. | Wissem |
| Qu'est-ce que la calibration ? | Les probabilités sont recalibrées (sigmoïde) pour que 0,10 veuille dire ~10 % de risque ; c'est pour cela que le Brier passe à 0,096. | Wissem |
| Qu'est-ce que le drift affiché ? | Une **simulation** par rééchantillonnage de la validation (âge, urgences), pas un concept drift ; PSI et seuils dans `monitoring.yaml`. | Wissem |
| Comment le modèle est-il promu ? | Gates dans Prefect : bat le Dummy, lift d'AP, recall@k, AP test, pas pire que le champion ; sinon le champion reste en place. | Akrem / Wissem |
| Comment le réentraînement est-il approuvé ? | Flow `approved-retraining` met le run en pause ; un humain remplit le formulaire dans l'UI Prefect ; sans approbation rien n'est entraîné. | Akrem |
| Que fait la CI ? | Ruff check + format, 124 tests Pytest avec couverture, build Docker, et job CML avec rapport et artefacts sur la PR. | Akrem |
| Comment le service est-il déployé sans coupure ? | Deux couleurs derrière un proxy nginx ; `deploy/switch.sh green` recrée la couleur inactive, vérifie `/health`, puis bascule ; rollback possible. | Akrem |
| Quelles sont les limites ? | Données américaines 1999–2008, cibles manquées, historique supposé chronologique, dérive simulée, validation métier par un signataire non réalisée ici. | Tous |

---

## 5. Preuves à montrer le jour J

- **DVC :** `.dvc/config` → `storage s3://carereturn-dvc-groupe1-2026` ; `dvc remote list` et `dvc push` déjà exécutés.
- **CI/CML :** onglet Actions de la PR : lint, tests, Docker verts ; commentaire CML avec tableau des métriques, courbe PR, matrice de confusion et résumé de dérive (artefacts `pipeline-reports`).
- **Prefect :** UI `http://127.0.0.1:4200` → deux runs visibles : `weekly-training` planifié et `approved-retraining` avec approbation nominative ; détails dans `docs/PREFECT_REHEARSAL.md`.
- **Revue :** `docs/REVIEWS.md` + `.github/CODEOWNERS` (Ghada, Wissem, Akrem).
- **Modèle :** `reports/test_metrics.json`, `reports/val_metrics.json`, MLflow Registry alias `champion`.
- **Service :** `http://localhost:8000/` (interface web), `/docs` (Swagger), `deploy/switch.sh`.

## 6. Répartition de la démo (10 minutes)

1. **Ghada (2 min)** : données, validation, split, DVC remote, preuve `dvc status` / `dvc remote list`.
2. **Wissem (3 min)** : features historique, modèles, calibration, résultats test et cibles manquées, drift simulé.
3. **Akrem (3 min)** : API + Docker, CI/CML sur la PR, Prefect (run planifié + approbation), Blue/Green et Prometheus.
4. **Tous (2 min)** : questions jury — chacun répond sur son périmètre, les trois savent redire le pipeline, les deux cibles manquées et l'hypothèse `encounter_id`.
