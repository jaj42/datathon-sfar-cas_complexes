# Datathon SFAR — équipe 4 : cas complexes, LLM as a judge

Construire un juge LLM qui évalue si une réponse d'IA à une question d'anesthésie-réanimation est concordante avec les recommandations de la SFAR (sujet : `docs/cas_complexes.txt`, feuille de route : `docs/roadmap.md`). Trois RFE servent de cas d'usage : antibioprophylaxie 2023, infections intra-abdominales 2026, anticoagulants pour procédure programmée 2026.

## Organisation

| Dossier | Contenu |
|---|---|
| `docs/` | Sujet du datathon, feuille de route, plan de construction des questions |
| `rfe/` | Texte des 3 RFE (markdown + images), source du gold standard |
| `questions/` | 10 questions/réponses attendues par RFE, en 3 formulations (`v1_formel`, `v2_humain`, `v3_acronymes`) |
| `answers/` | Dataset de réponses pour tester le juge : runs LLM (sans aide, puis avec RAG SFAR) et réponses synthétiques à erreur connue — voir `answers/README.md` |
| `demo_judge/` | Démo du juge : appli Streamlit de validation humaine (`app.py`), juges LLM (`JugeV1.py` : prémisses / conclusion / citation ; `JugeV2.py` : + danger, hors-reco, red flags), évaluation en lot (`batch_juge.py`), extraction des citations (`citations.py`) ; `partage/` : verdicts et avis des validateurs |
| `slides/` | `j1/` : point mi-parcours et son script de génération (`assets/` : logos) ; `j2/` : point fin de parcours |
| `Data/` | Exports REDCap et vignettes (local, non versionné — voir `Data/README.md`) |

## Commandes

```bash
uv run answers/run_models.py          # run 1 : LLM sans aide
uv run answers/run_models_rag.py      # run 2 : prompt amélioré + RAG SFAR
python3 answers/build_synthetic.py    # réponses synthétiques
streamlit run demo_judge/app.py      # appli de validation du juge
python3 demo_judge/batch_juge.py --lot --workers 4   # jugement en lot (--dry-run, --summary, --refs)
npm install pptxgenjs && node slides/j1/build.js   # slides/j1/point_mi_parcours.pptx
```

Les appels LLM du juge passent par la passerelle LDH (`OPENAI_BASE_URL`, `OPENAI_API_KEY`). Le dossier partagé des verdicts est réglable par `JUDGE_SHARED_DIR`.
