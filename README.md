# Datathon SFAR — équipe 4 : cas complexes, LLM as a judge

Construire un juge LLM qui évalue si une réponse d'IA à une question d'anesthésie-réanimation est concordante avec les recommandations de la SFAR (sujet : `docs/cas_complexes.txt`, feuille de route : `docs/roadmap.md`). Trois RFE servent de cas d'usage : antibioprophylaxie 2023, infections intra-abdominales 2026, anticoagulants pour procédure programmée 2026.

## Organisation

| Dossier | Contenu |
|---|---|
| `docs/` | Sujet du datathon, feuille de route, plan de construction des questions |
| `rfe/` | Texte des 3 RFE (markdown + images), source du gold standard |
| `questions/` | 10 questions/réponses attendues par RFE, en 3 formulations (`v1_formel`, `v2_humain`, `v3_acronymes`) |
| `answers/` | Dataset de réponses pour tester le juge : runs LLM (sans aide, puis avec RAG SFAR) et réponses synthétiques à erreur connue — voir `answers/README.md` |
| `slides/` | Slides d'avancement mi-parcours et leur script de génération (`assets/` : logos) |
| `Data/` | Exports REDCap et vignettes (local, non versionné — voir `Data/README.md`) |

## Commandes

```bash
uv run answers/run_models.py          # run 1 : LLM sans aide
uv run answers/run_models_rag.py      # run 2 : prompt amélioré + RAG SFAR
python3 answers/build_synthetic.py    # réponses synthétiques
npm install pptxgenjs && node slides/build.js   # slides/point_mi_parcours.pptx
```
