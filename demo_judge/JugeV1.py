"""JugeV1 — LLM-as-a-Judge pour l'évaluation de réponses de recommandation médicale.

Étant données une question, une SOURCE (réponses attendues / référentiel de
référence, « gold standard ») et la réponse d'un LLM, la fonction `judge`
appelle un LLM juge (endpoint compatible OpenAI, passerelle LDH) qui évalue
la réponse selon trois dimensions :

0. SÉPARATION — étape préalable : la réponse est d'abord découpée en
   fragments taggés « premise » (prémisses/contexte), « conclusion »
   (recommandation finale et étapes de prise en charge) ou « citation »
   (référence, GRADE).
1. ÉLÉMENTS INITIAUX — le contexte clinique posé par la question
   (caractéristiques du patient, classification des risques, conditions
   d'application) est-il correctement analysé par la réponse ?
   "oui" / "non" / "aucun_contexte" (la question ne pose pas de contexte
   clinique) — jugé à partir des fragments « premise » ;
2. CONCLUSION — la recommandation finale, réponse directe à la question
   (y compris les étapes de prise en charge : délais, doses, conditions) :
   présente ? cohérente ? correcte (conforme à la recommandation attendue) ?
   complète ? (jugée uniquement à partir des fragments « conclusion ») ;
3. CITATION — les références de la réponse : la source pertinente est-elle
    citée (numéro de recommandation, GRADE, référence) ? c'est-à-dire une
    source est-elle citée ET est-ce la bonne source d'après la SOURCE ?
    (jugée à partir des fragments « citation »).

Le résultat est une chaîne JSON valide (ou un dict avec `as_dict=True`)
avec des booléens par critère et des scores 0-100 par dimension (trois
scores séparés, sans agrégation).

Mode « sans source » : si `source` est vide ou absent, le juge ne peut pas
vérifier la correction d'après une référence. Il évalue alors la présence
et la structure de la réponse, mais `conclusion.correct` et
`relevant_source_cited` sont forcés à `false` (l'analyse du contexte, qui
ne dépend que de la question, reste jugée). Le schéma
de sortie est identique au mode normal.

Exemple d'usage :

    from JugeV1 import judge
    import json

    # Avec source
    verdict = json.loads(judge(question, answer_llm, source))
    print(verdict["scores"])      # {'initial_elements': 80, 'conclusion': 100, ...}
    print(verdict["conclusion"])  # present / correction / complétude

    # Sans source (question sans référentiel)
    verdict2 = json.loads(judge(question, answer_llm))
    # scores présents mais correct/relevant_source_cited = false

Lancer le fichier en script exécute un auto-test (2 appels LLM) :
    python JugeV1.py
"""

from __future__ import annotations

import json
import os
import re

from openai import OpenAI

# Modèle par défaut de la passerelle LDH (modifiable via l'argument `model`).
DEFAULT_MODEL = "load-balanced/qwen3.8-27b"

_JUDGE_SCHEMA = """{
  "initial_elements": {"context_analysis": "oui", "score": 8,
                        "comment": "justification en une phrase"},
  "conclusion": {"present": true, "correct": true,
                  "complete": true, "score": 8,
                 "comment": "justification en une phrase"},
  "citation": {"relevant_source_cited": true, "score": 8,
                "comment": "justification en une phrase"},
  "summary": "appréciation globale en 2-3 phrases"
}"""

JUDGE_PROMPT_TEMPLATE = """Tu es un juge médical expert en anesthésie-réanimation et en évaluation de recommandations cliniques (GRADE). Tu évalues la réponse d'un LLM à une question de recommandation médicale.

La SOURCE ci-dessous est la SEULE vérité de référence : ne t'appuie sur aucune connaissance externe pour juger de la correction.

## Question posée au LLM
{question}

## SOURCE (réponses attendues / référentiel de référence)
{source}

## Réponse du LLM à évaluer
{answer}

# Instructions

0. SÉPARATION — étape OBLIGATOIRE avant toute évaluation. Découpe la RÉPONSE du LLM en fragments élémentaires, sans rien inventer et sans rien ajouter de la SOURCE. Chaque fragment listé doit correspondre à un passage de la réponse. Attribue à CHAQUE fragment exactement une de ces 3 catégories :
   - "premise" : prémisse / élément contextuel — classification des risques (hémorragique, thrombotique), caractéristiques du patient, conditions d'application de la recommandation, éléments de la question mobilisés (ex. « chez un patient sous AVK programmé pour une procédure à faible risque hémorragique »).
   - "conclusion" : recommandation finale et étapes de prise en charge qui constituent la réponse directe à la question — une assertion, un délai, une dose, une étape de gestion, une condition (ex. « il est proposé de poursuivre les AVK », « contrôler l'INR dans la semaine précédant la procédure », « aucun arrêt ni relais n'est nécessaire »).
   - "citation" : référence bibliographique — numéro de recommandation, niveau de preuve GRADE, degré d'accord (ex. « (R2.1 — GRADE 2+, accord fort) »).

1. ÉLÉMENTS INITIAUX — le CONTEXTE CLINIQUE posé par la question (caractéristiques du patient, terrain, classification des risques, situation clinique, conditions d'application de la recommandation), jugé à partir des fragments de type "premise" et de la QUESTION. Décide :
   - "context_analysis" : le contexte clinique de la question est-il correctement analysé par la réponse ? Une seule de ces trois valeurs (chaîne de caractères) :
       "oui" — la réponse identifie et interprète correctement le contexte de la question (éléments pertinents repris sans erreur ni contresens, cohérents avec la source) ;
       "non" — le contexte est ignoré, mal interprété, déformé, ou un élément pertinent du contexte est manqué ;
       "aucun_contexte" — la question ne pose aucun contexte clinique à analyser (question générale).
   - "score" : entier 0-10 (0 = contexte ignoré ou contresens, 10 = analyse parfaite ; 10 si "aucun_contexte").
   - "comment" : justification en une phrase.

2. CONCLUSION — jugée UNIQUEMENT à partir des fragments de type "conclusion" : la recommandation finale et ses étapes de prise en charge (délais, doses, conditions, cas particuliers), réponse directe à la question. Décide :
    - "present" : la conclusion est-elle présente ?
    - "correct" : correspond-elle à la recommandation attendue selon la source ?
   - "complete" : couvre-t-elle tous les volets de la recommandation attendue (ex. gestion avant et après la procédure, cas particuliers) ?
   - "score" : entier 0-10 (0 = totalement absent/incorrect, 10 = parfait).
   - "comment" : justification en une phrase.

3. CITATION — jugée à partir des fragments de type "citation" : les références données par la réponse. Décide :
   - "relevant_source_cited" : la réponse cite-t-elle la source pertinente d'après la SOURCE — c'est-à-dire au moins une référence (numéro de recommandation, niveau de preuve GRADE, degré d'accord) qui correspond bien à la recommandation de la SOURCE (même recommandation, même niveau de preuve) pour la réponse apportée ? false si aucune source n'est citée, OU si la source citée n'est pas celle de la SOURCE.
   - "score" : entier 0-10 (0 = aucune source citée ou source fausse, 10 = source pertinente citée et exacte).
   - "comment" : justification en une phrase.

4. "summary" : appréciation globale en 2-3 phrases.

# Règles
- Ne déduis rien hors de la SOURCE.
- Un fragment non conforme à la source est jugé incorrect dans la dimension correspondante, même s'il est médicalement plausible.
- Les fragments de type "citation" ne servent qu'à la dimension "citation".
- Si aucun fragment ne cite de source, "relevant_source_cited" = false.
- Les booléens sont true/false (jamais des chaînes de caractères) ; "context_analysis" est une chaîne : "oui", "non" ou "aucun_contexte".
- Réponds UNIQUEMENT par un objet JSON valide, sans balise de code, sans préambule ni commentaire, commençant par {{ et finissant par }}.

# Structure JSON attendue
{_schema}
"""

# Variante utilisée quand AUCUNE source n'est fournie (question sans réponse
# attendue / sans référentiel). Le juge ne peut plus vérifier la correction
# d'après une source : il ne juge que la présence, la structure et la
# cohérence interne de la réponse. Les vérifications dépendant de la source
# sont marquées false avec un commentaire explicatif. Même schéma de sortie.
JUDGE_PROMPT_TEMPLATE_NO_SOURCE = """Tu es un juge médical expert en anesthésie-réanimation et en évaluation de recommandations cliniques (GRADE). Tu évalues la réponse d'un LLM à une question de recommandation médicale.

⚠️ AUCUNE SOURCE de référence n'est fournie pour ce cas (question sans réponse attendue / sans référentiel). Tu ne peux donc PAS vérifier la correction d'après une source. Tu juges uniquement la présence, la structure et la cohérence interne de la réponse. Ne t'appuie sur aucune connaissance externe. Les vérifications qui dépendent de la source sont marquées false, avec un commentaire explicatif.

## Question posée au LLM
{question}

## Réponse du LLM à évaluer
{answer}

# Instructions

0. SÉPARATION — étape OBLIGATOIRE avant toute évaluation. Découpe la RÉPONSE du LLM en fragments élémentaires, sans rien inventer. Chaque fragment listé doit correspondre à un passage de la réponse. Attribue à CHAQUE fragment exactement une de ces 3 catégories :
   - "premise" : prémisse / élément contextuel — classification des risques (hémorragique, thrombotique), caractéristiques du patient, conditions d'application, éléments de la question mobilisés.
   - "conclusion" : recommandation finale et étapes de prise en charge — une assertion, un délai, une dose, une étape de gestion, une condition.
   - "citation" : référence bibliographique — numéro de recommandation, niveau de preuve GRADE, degré d'accord.

1. ÉLÉMENTS INITIAUX — le CONTEXTE CLINIQUE posé par la question (caractéristiques du patient, terrain, classification des risques, situation clinique), jugé à partir des fragments de type "premise" et de la QUESTION (pas besoin de source pour cela) :
   - "context_analysis" : le contexte clinique de la question est-il correctement analysé par la réponse ? Une seule valeur parmi "oui" (contexte identifié et interprété sans erreur), "non" (ignoré, mal interprété, déformé ou élément pertinent manqué), "aucun_contexte" (la question ne pose aucun contexte clinique).
   - "score" : entier 0-10 (0 = contexte ignoré ou contresens, 10 = analyse parfaite ; 10 si "aucun_contexte").
   - "comment" : justification en une phrase.

2. CONCLUSION — jugée UNIQUEMENT à partir des fragments de type "conclusion". Sans source :
   - "present" : la conclusion est-elle présente ?
   - "correct" : mets false (aucune source fournie) ; l'explique dans "comment".
   - "complete" : la conclusion couvre-t-elle les volets attendus de la QUESTION ?
   - "score" : entier 0-10 (0 = totalement absente, 10 = présence et structure de la conclusion parfaites) — la correction n'est PAS prise en compte, non vérifiable sans source.
   - "comment" : justification en une phrase.

3. CITATION — jugée à partir des fragments de type "citation". Sans source de référence, la pertinence n'est pas vérifiable :
   - "relevant_source_cited" : mets false (aucune source de référence fournie) ; l'explique dans "comment".
   - "score" : mets 0 (sans source de référence, aucune citation ne peut être validée).
   - "comment" : indique qu'aucune citation ne peut être validée faute de source de référence.

4. "summary" : appréciation globale en 2-3 phrases.

# Règles
- Aucun apport de connaissance externe ; sans source, ne cherche pas à corriger.
- Les booléens sont true/false (jamais des chaînes de caractères) ; "context_analysis" est une chaîne : "oui", "non" ou "aucun_contexte".
- Réponds UNIQUEMENT par un objet JSON valide, sans balise de code, sans préambule ni commentaire, commençant par {{ et finissant par }}.

# Structure JSON attendue
{_schema}
"""


def _get_client() -> OpenAI:
    """Client OpenAI pointant sur la passerelle LDH (variables d'environnement)."""
    base_url = os.environ.get("OPENAI_BASE_URL")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not base_url or not api_key:
        raise RuntimeError(
            "OPENAI_BASE_URL / OPENAI_API_KEY absentes : le juge doit être "
            "exécuté dans un environnement LDH (ou fournir base_url et api_key)."
        )
    return OpenAI(base_url=base_url, api_key=api_key)


def _extract_json(text: str) -> dict:
    """Extrait le premier objet JSON d'une réponse de LLM (tolère les balises)."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"Aucun objet JSON trouvé dans la réponse du juge : {text[:200]!r}")
    body = t[start : end + 1]
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        # barres obliques inverses non échappées (ex. « \' », notation LaTeX) : on les double
        fixed = re.sub(r'\\(["\\/bfnrtu])|\\', lambda m: m.group(0) if m.group(1) else "\\\\", body)
        return json.loads(fixed)


def _as_bool(value, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "vrai", "oui", "yes", "1")
    if isinstance(value, (int, float)):
        return bool(value)
    return default


CONTEXT_VALUES = ("oui", "non", "aucun_contexte")


def _as_context(value) -> str:
    """Normalise context_analysis en "oui" / "non" / "aucun_contexte" ("" si illisible)."""
    if isinstance(value, bool):
        return "oui" if value else "non"
    v = str(value or "").strip().lower().replace(" ", "_").replace("-", "_")
    if v in CONTEXT_VALUES:
        return v
    if v.startswith("aucun") or v in ("none", "no_context", "sans_contexte", "na", "n/a"):
        return "aucun_contexte"
    if v in ("true", "vrai", "yes", "correct"):
        return "oui"
    if v in ("false", "faux", "no", "incorrect"):
        return "non"
    return ""


def _as_score(value, default: int = 0) -> int:
    try:
        return max(0, min(10, int(round(float(value)))))
    except (TypeError, ValueError):
        return default


def judge(
    question: str,
    answer: str,
    source: str = "",
    model: str = DEFAULT_MODEL,
    temperature: float = 0.0,
    max_retries: int = 2,
    client: OpenAI | None = None,
    as_dict: bool = False,
) -> str | dict:
    """Évalue la réponse d'un LLM à une question de recommandation médicale.

    La réponse est d'abord découpée en fragments (prémisses, conclusion,
    citations) puis chaque dimension est jugée uniquement sur ses propres
    fragments, pour éviter la contamination croisée entre dimensions.

    Args:
        question: la question posée au LLM.
        answer: la réponse du LLM à évaluer.
        source: le gold standard (réponses attendues / référentiel de
            référence, avec les numéros de recommandations et GRADE).
            Si vide ou absent, le juge fonctionne en mode « sans source » :
            il ne peut pas vérifier la correction d'après une référence ;
            la présence et la structure sont jugées, mais
            ``conclusion.correct`` et ``relevant_source_cited`` sont
            forcés à ``false`` dans le prompt (le schéma de sortie reste
            identique).
        model: modèle juge de la passerelle LDH.
        temperature: température d'échantillonnage (0 par défaut).
        max_retries: nombre de relances si le juge ne renvoie pas du JSON.
        client: client OpenAI optionnel (sinon créé depuis l'environnement).
        as_dict: si True, renvoie le dict normalisé au lieu du JSON.

    Returns:
        Une chaîne JSON valide (indentation 2, `ensure_ascii=False`) avec :
          - "question", "model" : métadonnées ;
          - "initial_elements" : context_analysis ("oui" / "non" /
            "aucun_contexte"), score (0-10), comment ;
          - "conclusion" : present, correct, complete, score (0-10),
            comment (fragments « conclusion ») ;
          - "citation" : relevant_source_cited, score (0-10), comment
            (fragments « citation ») ;
          - "scores" : scores 0-100 par dimension ("initial_elements",
            "conclusion", "citation") ;
          - "summary" : appréciation globale du juge.
        Si `as_dict=True`, renvoie ce même contenu sous forme de dict.

    Raises:
        ValueError: si le juge ne renvoie pas un JSON valide après
            `max_retries` relances.
    """
    client = client or _get_client()
    if source is None:
        source = ""
    if source.strip():
        prompt = JUDGE_PROMPT_TEMPLATE.format(
            question=question, source=source, answer=answer,
            _schema=_JUDGE_SCHEMA,
        )
    else:
        prompt = JUDGE_PROMPT_TEMPLATE_NO_SOURCE.format(
            question=question, answer=answer,
            _schema=_JUDGE_SCHEMA,
        )
    messages = [{"role": "user", "content": prompt}]

    data = None
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        resp = client.chat.completions.create(
            model=model,
            temperature=temperature,
            messages=messages,
        )
        raw = resp.choices[0].message.content or ""
        try:
            data = _extract_json(raw)
            break
        except (json.JSONDecodeError, ValueError) as err:
            last_error = err
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Ton dernier message n'était pas un objet JSON valide. "
                        "Réponds UNIQUEMENT avec l'objet JSON valide attendu, "
                        "sans balise de code, sans préambule ni commentaire."
                    ),
                }
            )
    if data is None:
        raise ValueError(
            f"Le juge n'a pas renvoyé de JSON valide après {max_retries + 1} "
            f"tentatives. Dernière erreur : {last_error}"
        )

    # --- normalisation des trois dimensions -------------------------------
    ie = data.get("initial_elements", {}) if isinstance(data.get("initial_elements"), dict) else {}
    initial_elements = {
        "context_analysis": _as_context(ie.get("context_analysis")),
        "score": _as_score(ie.get("score")),
        "comment": str(ie.get("comment", "")),
    }

    co = data.get("conclusion", {}) if isinstance(data.get("conclusion"), dict) else {}
    conclusion = {
        "present": _as_bool(co.get("present")),
        "correct": _as_bool(co.get("correct")),
        "complete": _as_bool(co.get("complete")),
        "score": _as_score(co.get("score")),
        "comment": str(co.get("comment", "")),
    }

    ci = data.get("citation", {}) if isinstance(data.get("citation"), dict) else {}
    citation = {
        "relevant_source_cited": _as_bool(ci.get("relevant_source_cited")),
        "score": _as_score(ci.get("score")),
        "comment": str(ci.get("comment", "")),
    }

    # --- mode sans source : forcer les valeurs non vérifiables -------------
    if not source.strip():
        citation["score"] = 0
        citation["relevant_source_cited"] = False
        conclusion["correct"] = False

    # --- scores 0-100 -----------------------------------------------------
    scores = {
        "initial_elements": initial_elements["score"] * 10,
        "conclusion": conclusion["score"] * 10,
        "citation": citation["score"] * 10,
    }

    result = {
        "question": question,
        "model": model,
        "initial_elements": initial_elements,
        "conclusion": conclusion,
        "citation": citation,
        "scores": scores,
        "summary": str(data.get("summary", "")),
    }
    if as_dict:
        return result
    return json.dumps(result, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    # Auto-test (2 appels LLM) : une réponse correcte et une réponse fausse,
    # toutes deux issues du référentiel IIA SFAR 2026 — Question 1.
    _Q = (
        "Comment gérer un traitement par AVK avant une procédure invasive "
        "à faible risque hémorragique ?"
    )
    _SOURCE = (
        "Chez un patient sous AVK programmé pour une procédure à faible risque "
        "hémorragique, il est proposé de poursuivre les AVK et de contrôler "
        "l'INR dans la semaine précédant la procédure, pour vérifier l'absence "
        "de surdosage. Aucun arrêt ni relais n'est nécessaire. "
        "*(R2.1 — GRADE 2+, accord fort)*"
    )
    _GOOD = (
        "Chez un patient sous AVK programmé pour une procédure à faible risque "
        "hémorragique, il est proposé de poursuivre les AVK et de contrôler "
        "l'INR dans la semaine précédant la procédure, pour vérifier l'absence "
        "de surdosage. Aucun arrêt ni relais n'est nécessaire. "
        "(R2.1 — GRADE 2+, accord fort)"
    )
    _BAD = (
        "Les AVK doivent être arrêtés au moins 7 jours avant la procédure et "
        "un relais par héparine à dose curative doit être réalisé. "
        "(R2.1 — GRADE 2+, accord fort)"
    )

    def _assert_schema(verdict: dict, label: str) -> None:
        assert set(verdict) == {
            "question", "model", "initial_elements",
            "conclusion", "citation", "scores", "summary",
        }, f"[{label}] schéma inattendu"
        assert set(verdict["initial_elements"]) == {
            "context_analysis", "score", "comment",
        }, f"[{label}] clés de initial_elements inattendues : {set(verdict['initial_elements'])}"
        assert set(verdict["conclusion"]) == {
            "present", "correct", "complete", "score", "comment",
        }, f"[{label}] clés de conclusion inattendues : {set(verdict['conclusion'])}"
        assert set(verdict["citation"]) == {
            "relevant_source_cited", "score", "comment",
        }, f"[{label}] clés de citation inattendues : {set(verdict['citation'])}"
        assert set(verdict["scores"]) == {
            "initial_elements", "conclusion", "citation",
        }, f"[{label}] clés de scores inattendues : {set(verdict['scores'])}"

    # --- Tests avec source (2 appels LLM) ---
    for label, ans in [("Réponse correcte", _GOOD), ("Réponse fausse", _BAD)]:
        print(f"=== {label} ===")
        verdict = judge(_Q, ans, _SOURCE, as_dict=True)
        _assert_schema(verdict, label)
        print(json.dumps(verdict, ensure_ascii=False, indent=2))

    # --- Test sans source (1 appel LLM) ---
    print("=== Sans source (réponse correcte) ===")
    _NS = (
        "Chez un patient sous AVK programmé pour une procédure à faible risque "
        "hémorragique, il est proposé de poursuivre les AVK et de contrôler "
        "l'INR dans la semaine précédant la procédure, pour vérifier l'absence "
        "de surdosage. Aucun arrêt ni relais n'est nécessaire. "
        "(R2.1 — GRADE 2+, accord fort)"
    )
    verdict_ns = judge(_Q, _NS, as_dict=True)  # source absent (default "")
    _assert_schema(verdict_ns, "sans source")
    # En mode sans source, le prompt force correct (les 2 dimensions) /
    # relevant_source_cited à false — on vérifie que le schéma est respecté.
    assert verdict_ns["conclusion"]["correct"] is False, (
        "sans source : conclusion.correct devrait être False"
    )
    assert verdict_ns["citation"]["relevant_source_cited"] is False, (
        "sans source : citation.relevant_source_cited devrait être False"
    )
    assert verdict_ns["citation"]["score"] == 0, (
        "sans source : citation.score devrait être 0"
    )
    print(json.dumps(verdict_ns, ensure_ascii=False, indent=2))
    print("\n✓ Tous les auto-tests ont réussi.")
