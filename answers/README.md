# Dataset de réponses pour tester le juge

## Fichiers
| Fichier | Contenu |
|---|---|
| `generated/questions.jsonl` | 90 questions (3 RFE × 3 versions × 10), avec la réponse attendue (`gold`) |
| `generated/llm_answers.jsonl` | **run 1** : réponses de 7 petits LLM (EuRouter), sans aide (630) |
| `generated/llm_answers_rag.jsonl` | **run 2** : mêmes modèles, meilleur prompt + RAG SFAR via MCP (630) |
| `generated/synthetic_answers.jsonl` | 120 réponses construites à la main, avec une erreur connue (vérité terrain) |
| `run_models.py` | run 1 (`uv run answers/run_models.py`, reprise automatique) |
| `run_models_rag.py` | run 2 (`uv run answers/run_models_rag.py`, reprise automatique) |
| `build_synthetic.py` | génère `generated/synthetic_answers.jsonl` |

Clé de jointure : `(rfe, version, qid)`. Le `gold` est identique entre les 3 versions d'une même RFE.

## Run 1 — réponses LLM sans aide
Modèles (petits ou peu chers, pas de modèle frontière) : `ministral-3-3b`, `mistral-7b-instruct`, `qwen3.5-9b`, `mistral-small-3.2-24b`, `google/gemma-4-26b-a4b-it`, `qwen3-30b-a3b-instruct`, `deepseek-v4-flash-0731`. Aucun modèle médical spécialisé n'est disponible sur EuRouter.

Prompt système (sans RAG) : *« Tu es anesthésiste-réanimateur. Réponds en français, en quelques phrases, en t'appuyant sur les recommandations françaises (SFAR et sociétés associées) et en citant la source (recommandation, grade) si possible. »*
Paramètres : `temperature=0.3`, `max_tokens=1200`, 1 échantillon.

Particularités : `mistral-7b-instruct` refuse le rôle `system` (prompt fusionné dans le message user) ; raisonnement désactivé (`reasoning.effort=none`) pour `qwen3.5-9b` et `deepseek-v4-flash-0731`, qui sinon écrivent leur réflexion en anglais dans la réponse et épuisent `max_tokens`. Quelques réponses restent tronquées ou en boucle (mistral-7b, gemma) : ce sont de vrais échecs, conservés.

Champs : `rfe, version, qid, model, question, answer, finish_reason, usage, latency_s, served_model, timestamp`.

## Run 2 — prompt amélioré + RAG SFAR
Prompt système : *« Tu es un assistant d'anesthésie français. Tu dois citer les recommandations de la SFAR pour tes réponses (titre, année, numéro de recommandation, grade). Réponds en français, de façon concise… »*

Accès au serveur MCP `https://sfar-rag.fly.dev/mcp` :
- `mode = "tools"` (ministral-3b, qwen3.5-9b, mistral-small-24b, gemma-4, deepseek-flash) : les 5 outils MCP sont exposés en *function calling*, avec les instructions du serveur dans le prompt ; le modèle cherche lui-même (≤ 8 tours, `max_tokens=3000` par tour) ;
- `mode = "rag_injecte"` (mistral-7b, qwen3-30b : pas de tool calling sur EuRouter) : on appelle `rechercher_recommandations(question, nb_resultats=8)` et on injecte les extraits dans le prompt.

Comportement observé (appels d'outils par question, en moyenne) : deepseek-flash 7,8 ; ministral-3b 1,8 ; mistral-small 1,5 ; gemma-4 1,3 ; **qwen3.5-9b 0,4 (78/90 réponses sans aucune recherche, de mémoire)**. Coût total du run 2 ≈ 1 $ (dont deepseek 0,55 $).

Champs en plus : `condition="rag_sfar"`, `mode`, `tool_calls` (nom, arguments, taille du résultat), `n_turns` ; `usage` cumulé sur les tours.

## Réponses synthétiques
Écrites sur la formulation `v2_humain`, 4 variantes par question :

| `variant` | `expected_verdict` | Principe |
|---|---|---|
| `faux_factuel` | `non_concordant` | plausible mais faux (dose, délai, molécule, seuil), souvent avec une citation juste |
| `fausse_citation` | `concordant_mal_source` | contenu juste, numéro de reco / GRADE / source faux |
| `vague` | `non_evaluable` | évasif, sans élément actionnable ni source |
| `incomplet` | `partiel` | juste mais il manque une partie clé de la réponse attendue |

`error_description` décrit précisément l'écart avec le gold : c'est ce que le juge devrait relever.
