"""Extraction, par LLM, des références citées dans une réponse et de la référence attendue.

Aide à la validation humaine de la dimension « citation » du juge : l'appli
affiche, sous la citation, les références trouvées dans la réponse (numéro de
recommandation, niveau de preuve, source) et la référence attendue d'après la
vérité, avec une indication de correspondance.

Les résultats sont mis en cache dans le dossier partagé (references.jsonl) :
une seule extraction par réponse, visible par tous les validateurs.
Pré-calcul pour tout le lot : python3 batch_juge.py --refs
"""
from __future__ import annotations

import json
import pathlib
import re
from datetime import datetime, timezone

from demo_judge import JugeV1

PROMPT = """Tu aides un médecin à vérifier les CITATIONS d'une réponse médicale.

## Réponse à analyser
{answer}

## Vérité attendue (référentiel)
{gold}

# Tâche
1. "citees" : liste TOUTES les références que la RÉPONSE cite explicitement (numéro de
   recommandation comme R1.2, niveau de preuve GRADE / grade / avis d'experts, degré d'accord,
   société savante ou document et année, article). N'invente rien : si la réponse ne cite
   aucune référence, renvoie une liste vide. Pour chacune :
   - "reference" : identifiant tel qu'écrit (ex. "R1.2", "RFE SFAR 2023", "ANSM 2020") ;
   - "niveau" : niveau de preuve / accord s'il est donné (ex. "GRADE 2+, accord fort",
     "avis d'experts", "grade C"), sinon "" ;
   - "extrait" : la phrase de la réponse qui porte cette citation (20 mots maximum) ;
   - "correspond" : "oui" si c'est la même recommandation que la vérité attendue (même numéro,
     ou même document et même niveau de preuve), "partiel" si le document est le bon mais le
     numéro ou le niveau de preuve diffère, "non" sinon.
2. "attendues" : la ou les références de la VÉRITÉ (ex. "R1.1" avec niveau "GRADE 1").

Réponds UNIQUEMENT par un objet JSON valide :
{{"citees": [{{"reference": "", "niveau": "", "extrait": "", "correspond": "oui"}}],
 "attendues": [{{"reference": "", "niveau": ""}}]}}
"""

_RE_REF = re.compile(
    r"\bR\s?\d+(?:\.\d+)*\b|GRADE\s*[0-9A-D][+-]?|grade\s+[A-D0-9][+-]?|avis d['’]experts?"
    r"|accord\s+(?:fort|relatif|faible)|\b(?:RFE|SFAR|HAS|ANSM|ESC|IDSA|SFAR/SPILF)\s?\d{4}\b",
    re.I)


def regex_refs(text: str) -> list[str]:
    """Repérage simple (secours si le LLM échoue)."""
    seen = []
    for m in _RE_REF.finditer(text or ""):
        t = " ".join(m.group(0).split())
        if t.lower() not in [s.lower() for s in seen]:
            seen.append(t)
    return seen


def extract_refs(answer: str, gold: str, model: str = JugeV1.DEFAULT_MODEL, client=None) -> dict:
    client = client or JugeV1._get_client()
    resp = client.chat.completions.create(
        model=model, temperature=0.0,
        messages=[{"role": "user", "content": PROMPT.format(answer=answer, gold=gold or "(aucune)")}])
    data = JugeV1._extract_json(resp.choices[0].message.content or "")
    citees, vus = [], set()
    for c in data.get("citees") or []:
        if isinstance(c, dict) and c.get("reference"):
            k = (str(c["reference"]).strip().lower(), str(c.get("extrait", "")).strip().lower())
            if k not in vus:  # doublons renvoyés par le LLM
                vus.add(k)
                citees.append(c)
    for c in citees:
        c["correspond"] = str(c.get("correspond", "")).strip().lower()
        if c["correspond"] not in ("oui", "partiel", "non"):
            c["correspond"] = ""
    attendues = [a for a in data.get("attendues") or [] if isinstance(a, dict) and a.get("reference")]
    return {"citees": citees, "attendues": attendues, "model": model,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def load_cache(path: pathlib.Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                out[r["key"]] = r
            except (json.JSONDecodeError, KeyError):
                continue
    return out


def append_cache(path: pathlib.Path, key: str, refs: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, **refs}, ensure_ascii=False) + "\n")
