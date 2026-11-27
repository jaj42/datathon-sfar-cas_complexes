# Datathon SFAR — équipe 4 : cas complexes, LLM as a judge

Construire un juge LLM qui évalue si une réponse d'IA à une question d'anesthésie-réanimation est concordante avec les recommandations de la SFAR (sujet : `docs/cas_complexes.txt`, feuille de route : `docs/roadmap.md`). Trois RFE servent de cas d'usage : antibioprophylaxie 2023, infections intra-abdominales 2026, anticoagulants pour procédure programmée 2026.

## Organisation

| Dossier | Contenu |
|---|---|
| `docs/` | Sujet du datathon, feuille de route, plan de construction des questions |
| `rfe/` | Texte des 3 RFE (markdown + images), source du gold standard |
| `questions/` | 10 questions/réponses attendues par RFE, en 3 formulations (`v1_formel`, `v2_humain`, `v3_acronymes`) |
| `answers/` | Dataset de réponses pour tester le juge : runs LLM (sans aide, puis avec RAG SFAR) et réponses synthétiques à erreur connue — voir `answers/README.md` |
| `demo_judge/` | Démo du juge, paquet Python géré par uv (`src/demo_judge/`) : appli Streamlit de validation humaine (`app.py`), juges LLM (`JugeV1.py` : prémisses / conclusion / citation ; `JugeV2.py` : + danger, hors-reco, red flags), évaluation en lot (`batch_juge.py`), extraction des citations (`citations.py`) ; `partage/` : verdicts et avis des validateurs |
| `slides/` | `j1/` : point mi-parcours et son script de génération (`assets/` : logos) ; `j2/` : point fin de parcours |
| `Data/` | Exports REDCap et vignettes (local, non versionné — voir `Data/README.md`) |

## Commandes

```bash
uv run answers/run_models.py          # run 1 : LLM sans aide
uv run answers/run_models_rag.py      # run 2 : prompt amélioré + RAG SFAR
python3 answers/build_synthetic.py    # réponses synthétiques
uv run --project demo_judge demo-judge   # appli de validation du juge (http://localhost:8501)
uv run --project demo_judge demo-judge-batch --lot --workers 4   # jugement en lot (--dry-run, --summary, --refs)
docker compose -f demo_judge/docker-compose.yml up -d            # appli en conteneur
docker compose -f demo_judge/docker-compose.yml run --rm batch --lot --dry-run   # lot en conteneur
npm install pptxgenjs && node slides/j1/build.js   # slides/j1/point_mi_parcours.pptx
```

Les appels LLM (scripts `answers/` et juge) passent par un routeur compatible OpenAI (EuRouter par défaut, ou OpenRouter), configuré par variables d'environnement (modèle : `demo_judge/.env.example`, à copier en `demo_judge/.env` pour Docker) :

| Variable | Rôle | Défaut |
|---|---|---|
| `LLM_BASE_URL` | Point d'entrée du routeur | `https://api.eurouter.ai/api/v1` (OpenRouter : `https://openrouter.ai/api/v1`) |
| `LLM_API_KEY` | Clé d'API du routeur | — (obligatoire) |
| `JUDGE_MODEL` | Modèle juge par défaut | `qwen3-30b-a3b-instruct` |
| `JUDGE_PROJECT_DIR` | Racine des données (`questions/`, `answers/`…) | racine du dépôt |
| `JUDGE_DATASET_DIR` | Jeu de réponses à juger | `answers/generated` |
| `JUDGE_SHARED_DIR` | Dossier partagé des verdicts et avis | `demo_judge/partage` |
| `JUDGE_RECOS_DIR` | Recommandations extraites (`RFE_*_recommandations.md`) | `recos_json` |
