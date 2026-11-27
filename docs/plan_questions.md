# Plan : questions/réponses en 3 versions pour 3 RFE SFAR

## Contexte
Datathon « LLM as a judge » (voir `roadmap.md`) : il faut des questions types avec une réponse de référence (gold standard) pour évaluer des LLM. Le travail sur l'IIA 2026 est fait (10 Q/R, ton humain, puis acronymes et fautes). On fait la même chose pour **antibioprophylaxie-2023** et **anticoagulants-procedure-programmee-2026**, en 3 versions de questions :
1. **v1_formel** : questions bien posées, au style académique.
2. **v2_humain** : un anesthésiste pose une question pragmatique à un collègue.
3. **v3_acronymes** : même chose, avec des acronymes cliniques (NAD, PAM, ATB, pt, AOD, HBPM, ABP…), des fautes de frappe et des négations sans « ne ».

Le corrigé (réponses courtes en prose, avec le numéro de la recommandation et son GRADE) est **identique dans les 3 versions**.

## Organisation des fichiers (choix de l'utilisateur)
```
questions/
  infections-intra-abdominales-2026/{v1_formel,v2_humain,v3_acronymes}.md
  antibioprophylaxie-2023/{v1_formel,v2_humain,v3_acronymes}.md
  anticoagulants-procedure-programmee-2026/{v1_formel,v2_humain,v3_acronymes}.md
```
- IIA : v1 = `git show 9131bcb:Questions_IIA_SFAR_2026.md`, v2 = `git show c36ae7c:…`, v3 = la copie de travail actuelle, qui n'est pas encore commitée. `git mv Questions_IIA_SFAR_2026.md questions/infections-intra-abdominales-2026/v3_acronymes.md` pour garder l'historique.
- Chaque fichier suit le format IIA : titre, référentiel, consignes, abréviations (v1 seulement), `## Questions`, `---`, `## Réponses attendues`.
- Sources : le texte local de chaque RFE (`rfe/antibioprophylaxie-2023/RFE-…md`, `rfe/anticoagulants-procedure-programmee-2026/RFE-20.4.2026-…md`) et le corpus SFAR (encadrés déjà extraits).

## Antibioprophylaxie 2023 (RFE SFAR) : 10 questions → réponse attendue
1. Moment de l'injection d'une céphalosporine → au plus tôt 60 min avant, au plus tard avant l'incision ou le début de la procédure [R1.1, GRADE 1].
2. Vancomycine → perfusion sur 60 min, à débuter entre 60 et 30 min avant l'incision [R1.2, AE].
3. Chirurgie qui se prolonge → réinjecter [R1.3.1, GRADE 1], à demi-dose toutes les 2 demi-vies : céfoxitine 1 g, céfuroxime 0,75 g et amox-clav 1 g toutes les 2 h ; céfazoline 1 g et clindamycine 450 mg toutes les 4 h ; vancomycine 10 mg/kg toutes les 8 h. Pas de réinjection pour la gentamicine, le métronidazole et la teicoplanine [R1.3.2, GRADE 2].
4. Prolonger l'antibioprophylaxie après la fin de l'intervention ? → non, sauf exceptions prévues dans les tableaux [R1.4, GRADE 1].
5. Patient obèse → ne pas augmenter la dose de céphalosporine [R1.5.1, GRADE 2] ni d'amox-clav [R1.5.2, AE], sauf cas particuliers (IMC > 50).
6. Patient obèse et allergique → clindamycine 900 / 1200 / 1600 mg selon l'IMC ; gentamicine 6–7 mg/kg de poids ajusté ; vancomycine 20 mg/kg de poids total ; pas de teicoplanine [R1.6, AE].
7. Portage d'E-BLSE en chirurgie colorectale → dépistage rectal dans le mois si la prévalence est ≥ 10 % ; si positif, antibioprophylaxie ciblée sur la souche ; décision multidisciplinaire [R1.7.1–R1.7.3, AE].
8. Colectomie programmée → la veille au soir, tobramycine 200 mg + métronidazole 1 g per os ; au bloc, céfoxitine 2 g, puis 1 g si > 2 h et toutes les 2 h [tableau colorectal, GRADE 1 / AE].
9. Prothèse de hanche ou de genou → céfazoline 2 g, puis 1 g si > 4 h ; en cas d'allergie et de prothèse de hanche par voie antérieure, préférer vancomycine ou teicoplanine à la clindamycine ; pas d'antibioprophylaxie pour une ablation de matériel d'ostéosynthèse [tableau ortho, AE].
10. Cure de hernie → avec prothèse : céfazoline 2 g (alternative : céfuroxime 1,5 g) ; sans prothèse : pas d'antibioprophylaxie [tableau paroi, GRADE 2].

## Anticoagulants pour procédure programmée 2026 (RFE GIHP/SFAR) : 10 questions → réponse attendue
1. AVK et geste à faible risque hémorragique → poursuivre, contrôler l'INR dans la semaine précédente [2.1, GRADE 2+].
2. AOD et geste à faible risque → sauter la prise de la veille au soir et celle du matin, reprendre ≥ 6 h après le geste [2.2, GRADE 2+].
3. AVK et geste à risque élevé → dernière prise de warfarine à J-6, de fluindione à J-5, d'acénocoumarol à J-4 ; INR la veille ; si INR > 1,5 (> 1,2 en neurochirurgie intracrânienne ou pour un geste neuraxial), 2–5 mg de vitamine K per os, puis INR le lendemain [3.1, 3.2, GRADE 2+].
4. AOD et geste à risque élevé → dernière prise à J-3 sans relais si la fonction rénale est normale [3.3/5.5] ; DFGe 30–49 : J-3 pour les anti-Xa, J-5 pour le dabigatran [10.3.1, GRADE 2+] ; DFGe < 30 : anti-Xa à J-5 [10.3.2, AE].
5. FA sous AVK → pas de relais sans antécédent d'AVC, d'AIT ou d'embolie [5.2, GRADE 1] ; si antécédent, relais par HBPM curative du soir de J-3 jusqu'au matin de J-1 au plus tard, sans anti-Xa systématique [5.3, GRADE 2+].
6. FA avec AVC ischémique récent → différer la procédure au-delà de 3 mois si possible [5.1, GRADE 2+].
7. Reprise après un geste à risque élevé → AVK dans les 24 h, sans dose de charge ni relais curatif [4.1, 5.4, GRADE 1+] ; AOD entre 48 et 72 h, sans relais curatif [5.6, GRADE 2+].
8. Valve mécanique → relais préopératoire par HBPM curative en 2 injections par jour, du soir de J-3 au matin de J-1, sans anti-Xa [6.1] ; en postopératoire, pas de relais pour une valve aortique à double ailette, en rythme sinusal, sans antécédent thrombotique et avec AVK repris dans les 24 h [6.3] ; sinon relais débuté entre 48 et 72 h et poursuivi jusqu'au premier INR ≥ 2 [6.4] (GRADE 2+).
9. MTEV → classes de risque [7.1] ; AVK et risque modéré : pas de relais [7.5] ; EP ou TVP proximale < 1 mois sous AOD : stratégie multidisciplinaire [7.8] ; TVP distale : différer au-delà de 1 mois [7.13] ; post-AVK : relais par HBPM si EP ou TVP < 3 mois, ou déficit en protéine C ou S [7.6] ; pas de bas de contention [7.15, GRADE 1].
10. AVC péri-procédural → imagerie parenchymateuse et vasculaire en urgence ; appel de l'équipe neurovasculaire (reperfusion possible jusqu'à 24 h) ; décubitus dorsal ; pas d'antithrombotique avant l'imagerie ; tolérer une PA jusqu'à 220/120 [9.1, GRADE 1+].

## Étapes
1. `mkdir questions/...` ; recréer les 3 versions de l'IIA à partir de git (git mv pour v3).
2. Pour chaque nouvelle RFE : écrire v1 (formel) + le corrigé, puis v2 (même corrigé, questions reformulées), puis v3 (v2 + acronymes et fautes).
3. Vérifier chaque réponse avec un `grep` dans le texte local de la RFE.
4. Commits : un pour la restructuration de l'IIA, un par nouvelle RFE.

## Vérification
- 9 fichiers, 10 questions chacun ; corrigé identique dans les 3 versions d'une même RFE (`diff` sur la partie après `---`).
- Chaque numéro de recommandation et chaque GRADE retrouvés dans la source (grep).
- v3 : les acronymes et les fautes sont présents uniquement dans les questions ; le corrigé reste propre.
