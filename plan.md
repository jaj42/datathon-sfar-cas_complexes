# Plan : 10 questions d'évaluation — RFE SFAR 2026 « Prise en charge thérapeutique des infections intra-abdominales de l'adulte »

## Contexte
Évaluer les connaissances des étudiants sur la RFE SFAR 2026 (IIA de l'adulte, 42 recommandations, champs 1 à 3). Les contenus ci-dessous viennent tous des encadrés gradés de la RFE (corpus SFAR, doc `rfe-infections-intra-abdominales-version-lecture-doc-finale-14-08-26-depose-site` + algorithme de synthèse). Ils remplacent la RFE 2015.

## Livrable
Document Quarto `/home/jaj/Desktop/tmp/datathon/QCM_IIA_SFAR_2026.qmd`, rendu en PDF (`QCM_IIA_SFAR_2026.pdf`), en français. Quarto 1.8.27 et LaTeX sont disponibles (vérifié avec `quarto check`).
- YAML : `lang: fr`, `format: pdf` (`documentclass: article`, `papersize: a4`, `geometry: margin=2cm`, `pdf-engine: xelatex`), titre, date, pas de code exécutable (aucun moteur nécessaire).
- Partie 1, « Questions » : 10 questions (QCM à réponse unique ou multiple, cas cliniques courts) qui couvrent les 3 champs, avec les propositions A–E sous forme de cases ☐.
- Saut de page (`{{< pagebreak >}}`), puis Partie 2, « Corrigé » : bonne(s) réponse(s), justification, numéro de la recommandation et GRADE pour chaque question, dans des callouts `callout-note` ; le tableau de durées (Q8) en tableau Markdown.

## Contenu prévu (question → réponse attendue [source])
1. **Contrôle de la source / instabilité hémodynamique** → contrôle chirurgical le plus vite possible + lavage de toute la cavité abdominale [R1.1.1, GRADE 1].
2. **Instabilité mal contrôlée en peropératoire** → « Damage control » / laparotomie écourtée, reprise à 24–48 h [R1.1.2, avis d'experts].
3. **IIA post-op, patient stable, collection accessible** → traitement mini-invasif en 1re intention (endoscopie interventionnelle ou drainage percutané) [R1.1.4, GRADE 2].
4. **IIA communautaire sans sepsis** → C3G (céfotaxime/ceftriaxone) + métronidazole ; ne pas couvrir les BLSE [R1.2.1, R1.2.2, GRADE 2].
5. **IIA communautaire en choc septique** → pipéracilline-tazobactam sans FdR de BLSE ; carbapénème si ≥ 1 FdR de BLSE (selon la prévalence locale) + liste des FdR de BLSE [R1.2.4, R1.2.5, GRADE 2].
6. **1er épisode d'IIA associée aux soins sans FdR de BMR** → céfépime + métronidazole (GRADE 1) ; pip-tazo si on ne peut pas doser le céfépime (avis d'experts) [R1.2.6, R1.2.7].
7. **IIA associée aux soins et FdR de BMR** → carbapénème si ≥ 2 critères, ou 1 seul en cas de sepsis/choc [R1.2.10, GRADE 1].
8. **Durées d'antibiothérapie (cas à apparier)** → appendicite compliquée : 2 j (GRADE 1) ; IIA communautaire compliquée avec source contrôlée : 4 j, y compris en cas de sepsis ou de drainage (GRADE 1) ; IIA associée aux soins sans sepsis : 4 j (avis d'experts) ; IIA associée aux soins avec sepsis/choc : 8 j (GRADE 2) ; complication post-op : 8 j (avis d'experts) [R2.2.2–R2.2.5, R3.3.4].
9. **Surveillance post-op à J1–J5 (QCM multiple, items « faux »)** → pas de dosage systématique de PCT/CRP, pas de relaparotomie systématique (hors damage control ou doute sur la vitalité digestive), pas de culture des liquides de drainage [R2.1.1, GRADE 2] ; + admission en soins critiques en cas de sepsis/choc [R1.3.1, GRADE 1].
10. **Antifongiques** → indications du probabiliste (levure à l'examen direct ou Peritonitis Score ≥ 3, **et** défaillance hémodynamique ou IIA associée aux soins) ; échinocandine si patient grave, FdR de résistance au fluconazole ou complication post-op ; sinon fluconazole ; arrêt si β-D-glucane négatif à J0 et J3 ; durée de 8 j si Candida positif et les critères sont réunis [algorithme fig. 3, R3.3.5, R2.3.1, R2.3.2].

## Étapes
1. Rédiger le `.qmd` : énoncés avec 4 à 5 propositions et des distracteurs plausibles (par exemple les anciens schémas 2015 comme pip-tazo + aminoside, ou les durées de 7 à 10 j).
2. Rédiger le corrigé en citant chaque recommandation et son GRADE.
3. `quarto render QCM_IIA_SFAR_2026.qmd --to pdf`.

## Vérification
- Le rendu doit se faire sans erreur LaTeX ; contrôler visuellement le PDF (lecture des pages avec l'outil Read) : accents, cases ☐, saut de page avant le corrigé.
- Relire chaque réponse en la comparant au texte verbatim des encadrés (déjà extraits du corpus SFAR).
- Vérifier : 10 questions, 3 champs couverts, tout en français, corrigé séparé.

## Évolutions après validation du plan
- Le format Quarto/PDF a été abandonné au profit d'un fichier Markdown simple.
- Les QCM ont été remplacés par des questions ouvertes avec des réponses courtes rédigées (citation de la recommandation et de son GRADE).
- Fichier final : `Questions_IIA_SFAR_2026.md`.
