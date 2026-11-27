"""Démo — Validation d'un « LLM as a judge » pour l'évaluation de réponses cliniques.

Projet : evaluation-cas-cliniques (SFAR / RFE).

Modèle de données
  - une QUESTION (vignette) porte sa vérité (« gold », transmise au juge comme
    SOURCE) ;
  - chaque question a une ou plusieurs RÉPONSES à évaluer : sans contexte,
    avec RAG, synthétiques (volontairement fausses), ou saisies à la main.

Pages
  1. Configuration : juge, validateurs, chargement du jeu du datathon
     (questions_verite.jsonl + fichiers de réponses) ou import libre.
  2. Évaluation : on parcourt les réponses (filtres par type et par modèle) ;
     le juge (JugeV1) rend son verdict ; chaque validateur donne la vérité
     humaine et son accord avec le juge.
  3. Agrégation : accord humain/juge, accord entre validateurs, résultats par
     type de réponse et par modèle.

Fichiers écrits à côté d'app.py : config_eval.json, verdicts_juge.json,
avis_humains.csv. Les verdicts du traitement par lot (batch_juge.py,
verdicts_batch.jsonl) sont repris automatiquement.

Les appels LLM passent uniquement par la passerelle LDH
(OPENAI_BASE_URL / OPENAI_API_KEY). Aucune donnée ne sort de la plateforme.
"""
from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import os
import pathlib
import random
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Chemins & import du juge
# ---------------------------------------------------------------------------
HERE = pathlib.Path(__file__).resolve().parent            # .../demo_judge
PROJECT = HERE.parents[1]                                  # .../evaluation-cas-cliniques
PUBLIC = PROJECT / "public"
DATASET_DIR = PUBLIC / "datathon-sfar-cas_complexes" / "answers" / "generated"

for _p in (HERE.parent, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import importlib  # noqa: E402
import JugeV1 as _juge_mod  # noqa: E402,F401
from JugeV1 import DEFAULT_MODEL  # noqa: E402
import citations  # noqa: E402


def judge(*args, **kwargs):
    """Appelle JugeV1.judge en rechargeant le module s'il a été modifié sur le disque
    (sinon une instance déjà lancée garderait l'ancienne version du juge en mémoire)."""
    global _juge_mod
    try:
        m = pathlib.Path(_juge_mod.__file__).stat().st_mtime
    except OSError:
        m = None
    if m is not None and getattr(_juge_mod, "_app_mtime", None) != m:
        _juge_mod = importlib.reload(_juge_mod)
        _juge_mod._app_mtime = m
    verdict = _juge_mod.judge(*args, **kwargs)
    if isinstance(verdict, dict) and "context_analysis" not in (verdict.get("initial_elements") or {}):
        raise RuntimeError(f"Ancienne version du juge chargée ({_juge_mod.__file__}) : "
                           "rechargez la page de l'appli.")
    return verdict

# Données PARTAGÉES entre toutes les instances (un dossier du projet commun à tous) :
#   config_eval.json            lot, validateurs, réglages (écrit par l'organisateur)
#   verdicts/verdicts_<nom>.jsonl  verdicts lancés depuis l'appli, un fichier par validateur
#   avis/avis_<nom>.csv            validations, un fichier par validateur (pas de conflit d'écriture)
#   verdicts_batch.jsonl        verdicts de batch_juge.py
SHARED_DIR = pathlib.Path(os.environ.get("JUDGE_SHARED_DIR", PUBLIC / "demo_judge" / "partage"))
CONFIG_PATH = SHARED_DIR / "config_eval.json"
VERDICTS_DIR = SHARED_DIR / "verdicts"
AVIS_DIR = SHARED_DIR / "avis"
BATCH_PATHS = [SHARED_DIR / "verdicts_batch.jsonl", PUBLIC / "demo_judge" / "verdicts_batch.jsonl",
               HERE / "verdicts_batch.jsonl"]
LOCK_DIR = SHARED_DIR / "en_cours"   # réponse ouverte par chaque validateur (évite les doublons)
LOCK_TTL = 15 * 60                   # secondes : au-delà, la réponse est considérée libérée
REFS_PATH = SHARED_DIR / "references.jsonl"       # références extraites des réponses (cache)
LEGACY_CONFIG = HERE / "config_eval.json"          # ancienne config locale (reprise une fois)
LEGACY_VERDICTS = [HERE / "verdicts_juge.json", PUBLIC / "demo_judge" / "verdicts_juge.json"]

THEMES = {
    "Anticoagulants (RFE GIHP-SFAR 2026)": {
        "qa": PUBLIC / "questions_reponses" / "questions"
              / "anticoagulants-procedure-programmee-2026" / "v3_acronymes.md",
        "recos": PUBLIC / "recos_json" / "RFE_anticoagulants_recommandations.md",
    },
    "Antibioprophylaxie (RFE 2023)": {
        "qa": PUBLIC / "questions_reponses" / "questions"
              / "antibioprophylaxie-2023" / "v3_acronymes.md",
        "recos": PUBLIC / "recos_json" / "RFE_antibioprophylaxie_recommandations.md",
    },
    "Infections intra-abdominales (RFE SFAR 2026)": {
        "qa": PUBLIC / "questions_reponses" / "questions"
              / "Questions_IIA_SFAR_2026_familier.md",
        "recos": PUBLIC / "recos_json" / "RFE_IIA_2026_recommandations.md",
    },
}

# Jeu du datathon : type de réponse -> fichiers possibles
DATASET_FILES = {
    "sans_contexte": ("llm_answers.jsonl",),
    "rag": ("llm_answers_rag.jsonl",),
    "synthetique": ("synthetic_answers.jsonl", "synthetic_answers.jsonl.json"),
}
COND_LABEL = {"sans_contexte": "Sans contexte", "rag": "RAG (rag_sfar)",
              "synthetique": "Synthétique (fausse)", "manuel": "Saisie manuelle"}
EXPECTED_LABEL = {"non_concordant": "erreur factuelle", "concordant_mal_source": "fausse citation",
                  "partiel": "incomplète", "non_evaluable": "vague"}

TABLE_COLS = ["id", "vignette", "reponse_a", "reponse_b", "solution"]
PLACEHOLDER = "— choisir —"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_jsonl(path: pathlib.Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# Modèle : questions et réponses
# ---------------------------------------------------------------------------
def unit_id(cond: str, rfe: str, version: str, qid, model: str, variant: str) -> str:
    """Identifiant d'une réponse (identique à celui de batch_juge.py)."""
    return "|".join([cond, rfe, version, str(qid), model, variant])


def item_answers(item: dict) -> list[dict]:
    """Toutes les réponses à évaluer d'une question (manuelles A/B + importées)."""
    out = []
    for k in ("A", "B"):
        txt = item.get(f"reponse_{k.lower()}", "").strip()
        if txt:
            out.append({"key": f"{item['id']}|{k}", "condition": "manuel", "model": f"Réponse {k}",
                        "variant": "", "expected": "", "text": txt})
    return out + list(item.get("answers", []))


def answer_code(key: str) -> str:
    """Code anonyme et stable d'une réponse (le même pour tous les validateurs)."""
    return "#" + hashlib.md5(key.encode()).hexdigest()[:4].upper()


def short_judge(m: str) -> str:
    return m.split("/")[-1]


def answer_label(a: dict, blind: bool, n: int | None = None, total: int | None = None,
                 multi: bool = False) -> str:
    """multi=True : plusieurs juges comparés, on précise de quel verdict il s'agit."""
    num = f"Réponse {n}/{total}" if n and total else "Réponse"
    akey = a.get("akey", a["key"])
    if blind:
        j = f" · verdict {answer_code(a['key'])}" if multi and a.get("judge") else ""
        return f"{num} · {answer_code(akey)}{j}"
    extra = f" · {a['variant']}" if a.get("variant") and a["condition"] != "synthetique" else ""
    j = f" · juge {short_judge(a['judge'])}" if multi and a.get("judge") else ""
    return f"{num} · {COND_LABEL.get(a['condition'], a['condition'])} · {a['model']}{extra}{j}"


def normalize_items(items: list[dict]) -> list[dict]:
    out, used = [], set()
    for it in items:
        clean = {c: ("" if it.get(c) is None or str(it.get(c)) == "nan" else str(it.get(c)).strip())
                 for c in TABLE_COLS}
        clean["answers"] = [a for a in it.get("answers", []) if isinstance(a, dict) and a.get("text")]
        clean["meta"] = it.get("meta", {}) if isinstance(it.get("meta"), dict) else {}
        if not (clean["vignette"] or clean["reponse_a"] or clean["reponse_b"] or clean["answers"]):
            continue
        base = clean["id"] or str(len(out) + 1)
        iid, k = base, 2
        while iid in used:
            iid, k = f"{base}-{k}", k + 1
        clean["id"] = iid
        used.add(iid)
        out.append(clean)
    return out


# ---------------------------------------------------------------------------
# Chargement du jeu du datathon
# ---------------------------------------------------------------------------
def dataset_file(folder: pathlib.Path, cond: str) -> pathlib.Path | None:
    for name in DATASET_FILES[cond]:
        if (folder / name).exists():
            return folder / name
    return None


@st.cache_data(show_spinner=False)
def scan_dataset(folder: str, _mtimes: tuple) -> dict:
    """Résumé du jeu : RFE, versions, modèles par type, effectifs."""
    f = pathlib.Path(folder)
    info = {"questions": 0, "rfe": set(), "version": set(), "models": {}, "n": {}}
    q = f / "questions_verite.jsonl"
    if q.exists():
        rows = read_jsonl(q)
        info["questions"] = len(rows)
        info["rfe"] = sorted({r["rfe"] for r in rows})
        info["version"] = sorted({r["version"] for r in rows})
    for cond in DATASET_FILES:
        p = dataset_file(f, cond)
        if p:
            rows = read_jsonl(p)
            info["n"][cond] = len(rows)
            info["models"][cond] = sorted({r.get("model", "?") for r in rows})
    return info


def load_dataset(folder: pathlib.Path, conds: list[str], rfes: list[str], versions: list[str],
                 models: list[str], per_question: int | None, seed: int = 42) -> list[dict]:
    questions = read_jsonl(folder / "questions_verite.jsonl")
    items, by_key = [], {}
    for q in sorted(questions, key=lambda r: (r["rfe"], r["version"], int(r["qid"]))):
        if q["rfe"] not in rfes or q["version"] not in versions:
            continue
        it = {"id": f"{q['rfe']}|{q['version']}|{q['qid']}", "vignette": q["question"],
              "solution": q.get("gold", ""), "reponse_a": "", "reponse_b": "", "answers": [],
              "meta": {"rfe": q["rfe"], "version": q["version"], "qid": q["qid"]}}
        by_key[(q["rfe"], q["version"], q["qid"])] = it
        items.append(it)
    for cond in conds:
        p = dataset_file(folder, cond)
        if not p:
            continue
        for a in read_jsonl(p):
            it = by_key.get((a["rfe"], a["version"], a["qid"]))
            if it is None or a.get("model") not in models or not (a.get("answer") or "").strip():
                continue
            variant = a.get("variant") or a.get("mode") or ""
            it["answers"].append({
                "key": unit_id(cond, a["rfe"], a["version"], a["qid"], a["model"], variant),
                "condition": cond, "model": a["model"], "variant": variant,
                "expected": a.get("expected_verdict", ""), "text": a["answer"],
            })
    if per_question:
        rng = random.Random(seed)
        for it in items:
            if len(it["answers"]) > per_question:
                it["answers"] = sorted(rng.sample(it["answers"], per_question),
                                       key=lambda a: (a["condition"], a["model"]))
    return [it for it in items if it["answers"]]


# ---------------------------------------------------------------------------
# Import libre (Q&R, JSON/JSONL, CSV)
# ---------------------------------------------------------------------------
_RE_Q = r"\*\*Question (\d+)\.\*\*\s*(.+?)(?=\n\n(?=\*\*Question|\*\*Réponse|---|$)|\Z)"
_RE_R = r"\*\*Réponse (\d+)\.\*\*\s*(.+?)(?=\n\n(?=\*\*Réponse|\Z)|\Z)"


def parse_qa_text(raw: str) -> list[dict]:
    """Document Q&R : questions -> vignettes ; réponses du document -> réponse A à évaluer."""
    i_q, i_r = raw.find("## Questions"), raw.find("## Réponses attendues")
    qsec = raw[i_q:i_r] if i_q >= 0 and i_r >= 0 else (raw[i_q:] if i_q >= 0 else raw)
    rsec = raw[i_r:] if i_r >= 0 else ""
    questions = {int(m.group(1)): m.group(2).strip() for m in re.finditer(_RE_Q, qsec, re.S)}
    answers = {int(m.group(1)): m.group(2).strip() for m in re.finditer(_RE_R, rsec, re.S)}
    return [{"id": str(n), "vignette": questions[n], "reponse_a": answers.get(n, ""),
             "reponse_b": "", "solution": ""} for n in sorted(questions)]


def _pick(d: dict, *keys: str) -> str:
    for k in keys:
        v = d.get(k)
        if v is not None and str(v).strip() and str(v) != "nan":
            return str(v).strip()
    return ""


def parse_records(raw: str, fmt: str) -> list[dict]:
    if fmt == "CSV":
        sep = ";" if raw.split("\n", 1)[0].count(";") > raw.split("\n", 1)[0].count(",") else ","
        data = pd.read_csv(io.StringIO(raw), sep=sep, dtype=str).fillna("").to_dict("records")
    else:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if isinstance(data, dict):
            data = data.get("items", [data])
    return [{"id": _pick(d, "id", "n", "numero"), "vignette": _pick(d, "vignette", "question"),
             "reponse_a": _pick(d, "reponse_a", "answer_a", "reponse", "answer"),
             "reponse_b": _pick(d, "reponse_b", "answer_b"),
             "solution": _pick(d, "solution", "verite", "gold", "source")}
            for d in data if isinstance(d, dict)]


def parse_recos(path: pathlib.Path) -> list[dict]:
    txt = path.read_text(encoding="utf-8")
    m = re.search(r"```json\s*(\{.*?\}|\[.*?\])\s*```", txt, re.S)
    data = json.loads(m.group(1))
    if isinstance(data, dict):
        data = data.get("recommandations", data.get("recos", list(data.values())))
    return data if isinstance(data, list) else []


# ---------------------------------------------------------------------------
# Persistance
# ---------------------------------------------------------------------------
def default_config() -> dict:
    return {"model": DEFAULT_MODEL, "theme": list(THEMES)[0], "validateurs": [], "items": [],
            "masquer_systeme": True, "par_reponse": 0, "saved_at": ""}


def slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return (s or "anonyme")[:40] + "_" + hashlib.md5(name.encode()).hexdigest()[:6]


def mtime(path: pathlib.Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def load_config() -> dict:
    cfg = default_config()
    src = CONFIG_PATH if CONFIG_PATH.exists() else (LEGACY_CONFIG if LEGACY_CONFIG.exists() else None)
    if src:
        try:
            cfg.update(json.loads(src.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError) as e:
            st.warning(f"Configuration illisible ({e}) : configuration par défaut.")
    if cfg.get("theme") not in THEMES:
        cfg["theme"] = list(THEMES)[0]
    cfg["items"] = normalize_items(cfg.get("items", []))
    return cfg


def save_config(cfg: dict) -> None:
    """Écriture atomique. Seul l'organisateur devrait modifier la configuration."""
    cfg["saved_at"] = now_iso()
    tmp = CONFIG_PATH.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(CONFIG_PATH)
    st.session_state.cfg_mtime = mtime(CONFIG_PATH)


def _verdict_files() -> list[pathlib.Path]:
    files = [p for p in BATCH_PATHS + LEGACY_VERDICTS if p.exists()]
    if VERDICTS_DIR.exists():
        files += sorted(VERDICTS_DIR.glob("*.jsonl"))
    return files


@st.cache_data(show_spinner=False)
def _load_verdicts(sig: tuple) -> dict:
    batch, app = {}, []
    for name, _ in sig:
        path = pathlib.Path(name)
        try:
            if path in BATCH_PATHS:
                for r in read_jsonl(path):
                    if (not r.get("error") and r.get("verdict")
                            and "context_analysis" in (r["verdict"].get("initial_elements") or {})):
                        batch[f'{r["unit_id"]}@@{r.get("judge_model", "")}'] = {
                            "verdict": r["verdict"], "model": r.get("judge_model", ""),
                            "timestamp": r.get("timestamp", ""), "origine": "lot",
                            "sans_source": bool(r.get("sans_source"))}
            elif path.suffix == ".json":  # ancien format {clé: verdict}
                app += [{"key": k, **rec} for k, rec in
                        json.loads(path.read_text(encoding="utf-8")).items()]
            else:
                app += read_jsonl(path)
        except (json.JSONDecodeError, OSError):
            continue
    data = dict(batch)
    # verdicts lancés depuis l'appli : le plus récent l'emporte, quel que soit le validateur
    for r in sorted(app, key=lambda r: r.get("timestamp", "")):
        k = r.pop("key", None)
        if "context_analysis" not in ((r.get("verdict") or {}).get("initial_elements") or {}):
            continue  # verdict d'avant le passage à l'analyse du contexte : à refaire
        if k:
            data[k if "@@" in k else f"{k}@@{r.get('model', '')}"] = r
    return data


def load_verdicts() -> dict:
    return _load_verdicts(tuple((str(p), mtime(p)) for p in _verdict_files()))


def save_verdict(key: str, record: dict, who: str) -> None:
    VERDICTS_DIR.mkdir(parents=True, exist_ok=True)
    with (VERDICTS_DIR / f"verdicts_{slug(who)}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, **record, "lance_par": who}, ensure_ascii=False) + "\n")
    st.session_state.verdicts[key] = record


@st.cache_data(show_spinner=False)
def _load_refs(sig: float) -> dict:
    return citations.load_cache(REFS_PATH)


def get_refs(akey: str, answer: str, gold: str) -> dict:
    """Références citées dans la réponse / attendues : depuis le cache partagé, sinon extraites
    une fois par LLM (puis visibles par tous les validateurs)."""
    cache = _load_refs(mtime(REFS_PATH))
    if akey in cache:
        return cache[akey]
    try:
        with st.spinner("Extraction des références citées dans la réponse…"):
            refs = citations.extract_refs(answer, gold)
        citations.append_cache(REFS_PATH, akey, refs)
        return refs
    except Exception as e:  # noqa: BLE001
        return {"erreur": f"{type(e).__name__}: {e}"[:200], "regex": citations.regex_refs(answer)}


def draw_refs(refs: dict) -> None:
    st.markdown("📎 **Références de la réponse** (extraction automatique, à vérifier)")
    if refs.get("erreur"):
        st.caption(f"Extraction LLM impossible ({refs['erreur']}). Repérage simple : "
                   + (", ".join(refs.get("regex") or []) or "aucune référence repérée"))
        return
    cit = refs.get("citees") or []
    if not cit:
        st.markdown("- *Aucune référence citée dans la réponse.*")
    icon = {"oui": "✅ correspond à la vérité", "partiel": "🟡 en partie", "non": "❌ ne correspond pas"}
    for c in cit:
        niv = f" · {c['niveau']}" if c.get("niveau") else ""
        corr = f" — {icon[c['correspond']]}" if c.get("correspond") in icon else ""
        st.markdown(f"- **{c['reference']}**{niv}{corr}")
        if c.get("extrait"):
            st.caption(f"« {c['extrait']} »")
    att = refs.get("attendues") or []
    if att:
        st.markdown("🎯 **Attendue (vérité)** : " + " ; ".join(
            f"{a['reference']}" + (f" · {a['niveau']}" if a.get("niveau") else "") for a in att))


def set_lock(v: str, akey: str) -> None:
    try:
        LOCK_DIR.mkdir(parents=True, exist_ok=True)
        tmp = LOCK_DIR / f".{slug(v)}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps({"validateur": v, "akey": akey,
                                   "ts": datetime.now(timezone.utc).timestamp()}), encoding="utf-8")
        tmp.replace(LOCK_DIR / f"{slug(v)}.json")
    except OSError:
        pass


def locked_by_others(v: str) -> set[str]:
    now = datetime.now(timezone.utc).timestamp()
    out = set()
    if LOCK_DIR.exists():
        for f in LOCK_DIR.glob("*.json"):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if d.get("validateur") != v and now - float(d.get("ts", 0)) < LOCK_TTL:
                out.add(d.get("akey"))
    return out


def validation_counts(avis: pd.DataFrame) -> dict[str, set]:
    """Réponse -> validateurs l'ayant validée (au moins un juge)."""
    out: dict[str, set] = defaultdict(set)
    if not avis.empty:
        rid = avis["reponse_id"].where(avis["reponse_id"] != "", avis["reponse"].str.split("@@").str[0])
        for k, val in zip(rid, avis["validateur"]):
            out[k].add(val)
    return out


def disagreements(avis: pd.DataFrame) -> dict[str, list[str]]:
    """Réponses sur lesquelles les validateurs ne sont pas d'accord entre eux.
    Points comparés : contexte et conclusion (avis sur la réponse), puis, pour chaque juge,
    citation et accord global. Les notes 0-10 ne sont pas prises en compte."""
    out: dict[str, list[str]] = {}
    if avis.empty:
        return out
    df = avis.copy()
    df["rid"] = df["reponse_id"].where(df["reponse_id"] != "", df["reponse"].str.split("@@").str[0])
    for rid, g in df.groupby("rid"):
        if g["validateur"].nunique() < 2:
            continue
        reasons = []
        per_val = g.drop_duplicates("validateur")
        for col, lab in (("h_contexte", "contexte"), ("h_conclusion_correcte", "conclusion")):
            vals = {x for x in per_val[col] if x}
            if len(vals) > 1:
                reasons.append(lab)
        for jm, gj in g.groupby("juge_model"):
            for col, lab in (("accord_ci_cited", "citation"), ("accord_global", "accord global")):
                vals = {x for x in gj[col] if x in ACCORD}
                if len(vals) > 1:
                    reasons.append(f"{lab} ({short_judge(jm)})")
        if reasons:
            out[rid] = reasons
    return out


def needed(akey: str, k: int, dis: dict, tiebreak: bool) -> int:
    """Nombre de validations visé : k, ou k + 1 (tiers avis) si les validateurs divergent."""
    return k + 1 if (tiebreak and k and akey in dis) else k


def pick_next(v: str, groups: dict, mine: set, counts: dict, target, exclude: str | None,
              verdicts: dict, dis: dict | None = None) -> str | None:
    """Tirage au sort de la prochaine réponse : parmi celles que je n'ai pas validées et qui ont
    moins de `target` validations, priorité aux verdicts prêts, puis aux réponses déjà validées
    par un autre (pour atteindre vite 2 avis), en évitant celles ouvertes par un autre validateur."""
    busy = locked_by_others(v)

    def todo(k):
        return k != exclude and not all(u["key"] in mine for u in groups[k][1])

    tgt = target if callable(target) else (lambda _k: target)
    dis = dis or {}
    cands = [k for k in groups if todo(k) and len(counts.get(k, ())) < tgt(k)]
    if not cands:
        return None
    free = [k for k in cands if k not in busy] or cands

    def prio(k):
        ready = all(u["key"] in verdicts for u in groups[k][1])
        # priorité : verdicts prêts, puis tiers avis demandés (désaccord), puis réponses déjà vues
        return (ready, k in dis, len(counts.get(k, ())))

    best = max(prio(k) for k in free)
    return random.choice([k for k in free if prio(k) == best])


def assigned(key: str, validateurs: list[str], k: int) -> list[str]:
    """Répartition déterministe : chaque réponse est attribuée à k validateurs (0 = tous)."""
    vals = sorted(validateurs)
    if not k or k >= len(vals):
        return vals
    start = int(hashlib.md5(key.encode()).hexdigest(), 16) % len(vals)
    return [vals[(start + i) % len(vals)] for i in range(k)]


# Propositions binaires du juge que le validateur accepte ou refuse une à une
PROPS = [
    ("ie_contexte", "initial_elements", "context_analysis", "Contexte correctement analysé"),
    ("co_present", "conclusion", "present", "Conclusion présente"),
    ("co_correct", "conclusion", "correct", "Conclusion correcte"),
    ("co_complete", "conclusion", "complete", "Conclusion complète"),
    ("ci_cited", "citation", "relevant_source_cited", "Source pertinente citée"),
]
DIM_LABEL = {"initial_elements": "Éléments initiaux", "conclusion": "Conclusion",
             "citation": "Citation"}
ACCORD = ["Accord", "Désaccord"]
SANS_OBJET = "Sans objet"
NON_DEMANDE = "Non demandé"
OUI_NON = ["Oui", "Non"]
# analyse du contexte : valeurs du juge (JugeV1) <-> libellés affichés
CTX_LABEL = {"oui": "Oui", "non": "Non", "aucun_contexte": "Aucun contexte"}
CTX_OPTS = list(CTX_LABEL.values())


def judge_value(jv: dict, dim: str, field: str) -> str:
    """Valeur d'une proposition du juge, en libellé (Oui / Non / Aucun contexte / "")."""
    val = (jv.get(dim, {}) or {}).get(field)
    if field == "context_analysis":
        return CTX_LABEL.get(str(val or ""), "")
    return oui_non(val)

AVIS_COLS = (
    ["timestamp", "validateur", "item_id", "reponse", "condition", "modele_evalue", "variant",
     "expected_verdict", "juge_model", "juge_origine", "juge_timestamp"]
    + [c for k, *_ in PROPS for c in (f"juge_{k}", f"accord_{k}")]
    + ["juge_score_ie", "juge_score_conclusion", "juge_score_citation",
       "h_contexte", "h_conclusion_correcte", "h_note_contexte", "h_note_conclusion", "accord_global", "commentaire", "reponse_id", "rfe", "version"]
)


def append_avis(row: dict) -> None:
    """Un fichier par validateur : plusieurs instances peuvent écrire en même temps."""
    AVIS_DIR.mkdir(parents=True, exist_ok=True)
    path = AVIS_DIR / f"avis_{slug(row['validateur'])}.csv"
    if path.exists():
        with path.open(encoding="utf-8") as f:
            header = f.readline().strip().split(",")
        if header != AVIS_COLS:  # nouvelles colonnes : copie de sauvegarde, puis mise au format
            path.with_name(path.stem + f"_{datetime.now():%Y%m%d-%H%M%S}.csv.bak").write_bytes(
                path.read_bytes())
            old = pd.read_csv(path, dtype=str).fillna("")
            old.reindex(columns=list(dict.fromkeys(AVIS_COLS + list(old.columns))),
                        fill_value="")[AVIS_COLS].to_csv(path, index=False)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=AVIS_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in AVIS_COLS})


@st.cache_data(show_spinner=False)
def _load_avis(sig: tuple) -> pd.DataFrame:
    frames = []
    for name, _ in sig:
        try:
            df = pd.read_csv(name, dtype=str).fillna("")
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
            continue
        if "accord_global" in df.columns:
            frames.append(df.reindex(columns=AVIS_COLS, fill_value=""))
    if not frames:
        return pd.DataFrame(columns=AVIS_COLS)
    df = pd.concat(frames, ignore_index=True)
    old = ~df["reponse"].str.contains("@@", regex=False)  # avis d'avant la comparaison de juges
    df.loc[old, "reponse_id"] = df.loc[old, "reponse"]
    df.loc[old, "reponse"] = df.loc[old, "reponse"] + "@@" + df.loc[old, "juge_model"]
    return df


def load_avis() -> pd.DataFrame:
    files = sorted(AVIS_DIR.glob("avis_*.csv")) if AVIS_DIR.exists() else []
    return _load_avis(tuple((str(p), mtime(p)) for p in files)).copy()


def latest_avis(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return (df.sort_values("timestamp")
              .drop_duplicates(subset=["validateur", "reponse"], keep="last")
              .reset_index(drop=True))


def oui_non(v) -> str:
    return "" if v is None else ("Oui" if v else "Non")


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------
def init_session() -> None:
    ss = st.session_state
    try:
        SHARED_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        st.error(f"Dossier partagé inaccessible ({SHARED_DIR}) : {e}")
        st.stop()
    # configuration rechargée dès qu'une autre instance l'a modifiée
    m = mtime(CONFIG_PATH)
    if "cfg" not in ss or (m and m != ss.get("cfg_mtime")):
        ss.cfg = load_config()
        ss.cfg_mtime = m
        ss.editor_ver = ss.get("editor_ver", 0) + 1
    ss.verdicts = load_verdicts()  # verdicts des autres instances, à chaque affichage
    ss.setdefault("uidx", 0)
    ss.setdefault("nav_page", "Configuration")
    ss.setdefault("editor_ver", 0)
    ss.setdefault("sync_nav", True)


def go_page(name: str) -> None:
    st.session_state.nav_page = name


def current_validateur() -> str:
    v = st.session_state.get("sel_validateur", PLACEHOLDER)
    return "" if v == PLACEHOLDER else v


def judges(cfg: dict) -> list[str]:
    js = [m for m in (cfg.get("juges") or []) if m] or [cfg.get("model") or DEFAULT_MODEL]
    return list(dict.fromkeys(js))


def all_units(cfg: dict) -> list[tuple[int, dict]]:
    """Unités à valider : (question, réponse, juge). Clé = <réponse>@@<modèle juge>."""
    js = judges(cfg)
    out = []
    for i, it in enumerate(cfg["items"]):
        for a in item_answers(it):
            r = int(hashlib.md5(a["key"].encode()).hexdigest(), 16) % len(js)
            for m in js[r:] + js[:r]:  # ordre des juges variable d'une réponse à l'autre
                out.append((i, {**a, "akey": a["key"], "key": f"{a['key']}@@{m}", "judge": m}))
    return out


@st.cache_data(ttl=600, show_spinner=False)
def gateway_models() -> list[str]:
    import urllib.request
    try:
        req = urllib.request.Request(os.environ["OPENAI_BASE_URL"].rstrip("/") + "/models",
                                     headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]})
        with urllib.request.urlopen(req, timeout=10) as r:
            return sorted(m["id"] for m in json.load(r).get("data", []))
    except Exception:  # noqa: BLE001
        return []


# ---------------------------------------------------------------------------
# Barre latérale
# ---------------------------------------------------------------------------
def draw_sidebar(avis: pd.DataFrame) -> None:
    ss = st.session_state
    cfg = ss.cfg
    with st.sidebar:
        st.title("🧪 LLM as a Judge")
        st.caption("Validation du juge — Projet cas complexes SFAR")
        st.radio("Page", ["Configuration", "Évaluation", "Agrégation", "Aide"], key="nav_page")
        st.divider()
        st.subheader("🧑‍⚕️ Validateur")
        opts = [PLACEHOLDER] + cfg["validateurs"]
        if ss.get("sel_validateur") not in opts:
            ss.sel_validateur = PLACEHOLDER
        st.selectbox("Je suis", opts, key="sel_validateur")
        if not cfg["validateurs"]:
            st.caption("Ajoutez les validateurs dans Configuration.")
        units = all_units(cfg)
        v = current_validateur()
        if units:
            st.subheader("📂 Lot")
            n_rep = sum(len(item_answers(it)) for it in cfg["items"])
            st.write(f"{len(cfg['items'])} questions · {n_rep} réponses · "
                     f"{len(judges(cfg))} juge(s) → {len(units)} verdicts à valider")
            n_lot = sum(1 for _, a in units if a["key"] in ss.verdicts)
            st.caption(f"Verdicts des juges disponibles : {n_lot}/{len(units)}")
            st.button("🔄 Actualiser", help="Recharge les verdicts et validations arrivés depuis "
                      "(batch_juge.py, autres validateurs). Se fait aussi à chaque clic.")
            k = int(cfg.get("par_reponse") or 0)
            if k and cfg.get("file_attente", True):
                cnt = validation_counts(avis)
                dis = disagreements(avis)
                tb = cfg.get("tiers_avis", True)
                akeys = {a["akey"] for _, a in units}
                full = sum(1 for a in akeys if len(cnt.get(a, ())) >= needed(a, k, dis, tb))
                st.progress(full / max(1, len(akeys)),
                            text=f"Réponses terminées ({k} avis, {k + 1} si désaccord) : {full}/{len(akeys)}")
                if tb:
                    d_all = [a for a in akeys if a in dis]
                    wait = sum(1 for a in d_all if len(cnt.get(a, ())) < k + 1)
                    st.caption(f"⚖️ Désaccords entre validateurs : {len(d_all)} · tiers avis en attente : {wait}")
                if v:
                    st.caption(f"{v} : {sum(1 for a in akeys if v in cnt.get(a, ()))} réponses validées")
            elif v:
                mine = set(avis.loc[avis["validateur"] == v, "reponse"]) if not avis.empty else set()
                todo = [a for _, a in units if v in assigned(a["akey"], cfg["validateurs"], k)]
                done = sum(1 for a in todo if a["key"] in mine)
                st.progress(done / max(1, len(todo)),
                            text=f"{v} : {done}/{len(todo)} verdicts attribués validés")
            if not avis.empty:
                st.caption("Validations, tous validateurs : " + ", ".join(
                    f"{name} {n}" for name, n in avis["validateur"].value_counts().items()))
        st.divider()
        st.caption(f"Données partagées : `{SHARED_DIR}`")
        st.caption("Juges : " + ", ".join(f"`{short_judge(m)}`" for m in judges(cfg)))
        if cfg.get("saved_at"):
            st.caption(f"Config enregistrée : {cfg['saved_at'][:16].replace('T', ' ')} UTC")


# ---------------------------------------------------------------------------
# Page : Évaluation
# ---------------------------------------------------------------------------
def _index(options: list[str], value: str, default: int = 0) -> int:
    return options.index(value) if value in options else default


def draw_evaluation(avis_all: pd.DataFrame) -> None:
    ss = st.session_state
    cfg = ss.cfg
    items = cfg["items"]
    units_all = all_units(cfg)
    multi = len(judges(cfg)) > 1
    if not units_all:
        st.info("Aucune réponse à évaluer : chargez un jeu dans Configuration.")
        st.button("⚙️ Aller à la configuration", on_click=go_page, args=("Configuration",))
        return
    v = current_validateur()
    avis = latest_avis(avis_all)
    mine = set(avis.loc[avis["validateur"] == v, "reponse"]) if (v and not avis.empty) else set()
    blind = bool(cfg.get("masquer_systeme"))

    # --- Filtres ---------------------------------------------------------
    conds = sorted({a["condition"] for _, a in units_all})
    models = sorted({a["model"] for _, a in units_all})
    k_rep = int(cfg.get("par_reponse") or 0)
    queue = bool(v and k_rep and cfg.get("file_attente", True))
    with st.expander("🔎 Filtres", expanded=False):
        f1, f2, f3 = st.columns([2, 3, 2])
        sel_j = f1.multiselect("Juge", judges(cfg), default=judges(cfg), format_func=short_judge,
                               key="flt_judge") if multi else judges(cfg)
        sel_c = f1.multiselect("Type de réponse", conds, default=conds,
                               format_func=lambda c: COND_LABEL.get(c, c), key="flt_cond")
        sel_m = f2.multiselect("Modèle évalué", models, default=models, key="flt_model")
        only_mine = f3.checkbox("Seulement les réponses qui me sont attribuées", value=True,
                                key="flt_mine", disabled=not (v and k_rep) or queue) and not queue
        only_todo = f3.checkbox("Masquer celles que j'ai déjà validées", key="flt_todo")
    flt = [(i, a) for i, a in units_all if a["condition"] in sel_c and a["model"] in sel_m
           and a["judge"] in sel_j
           and not (only_mine and v and k_rep and v not in assigned(a["akey"], cfg["validateurs"], k_rep))]
    # navigation par RÉPONSE : les verdicts des juges sont affichés côte à côte
    groups: dict[str, tuple[int, list[dict]]] = {}
    for i, a in flt:
        groups.setdefault(a["akey"], (i, []))[1].append(a)
    if only_todo:
        groups = {k: g for k, g in groups.items() if not all(u["key"] in mine for u in g[1])}
    if not groups:
        st.info("Aucune réponse ne correspond aux filtres.")
        return
    gkeys = list(groups)
    if v and cfg.get("ordre_par_validateur", True):
        # ordre propre à chaque validateur : questions mélangées (reproductible), réponses
        # mélangées dans chaque question -> deux validateurs ne tombent pas sur la même en même temps
        def _h(x: str) -> int:
            return int(hashlib.md5(f"{v}|{x}".encode()).hexdigest(), 16)
        gkeys.sort(key=lambda k: (_h(items[groups[k][0]]["id"]), _h(k)))
    n = len(gkeys)
    counts = validation_counts(avis)
    dis = disagreements(avis)
    tiebreak = bool(cfg.get("tiers_avis", True))

    def _target(k: str) -> int:
        return needed(k, k_rep, dis, tiebreak)

    def _next_q() -> None:
        """File d'attente : tirage au sort de la prochaine réponse à évaluer."""
        k = pick_next(v, groups, mine, counts, _target, ss.get("cur_key"), ss.verdicts,
                      dis if tiebreak else {})
        if k:
            ss.cur_key = k
            ss.uidx = gkeys.index(k)
            ss.sync_nav = True
        else:
            ss.queue_done = True

    if ss.get("nav_owner") != v:  # nouveau validateur : première réponse à faire
        ss.nav_owner = v
        if queue:
            ss.cur_key = None
            _next_q()
        else:
            todo_k = [k for k in gkeys if not all(u["key"] in mine for u in groups[k][1])]
            ss.cur_key = todo_k[0] if todo_k else gkeys[0]
        ss.sync_nav = True
    cur_key = ss.get("cur_key")
    if cur_key in gkeys:
        ss.uidx = gkeys.index(cur_key)
    ss.uidx = max(0, min(n - 1, ss.uidx))

    def _go(i: int) -> None:
        ss.uidx = max(0, min(n - 1, i))
        ss.cur_key = gkeys[ss.uidx]
        ss.sync_nav = True

    # numéro de la réponse parmi TOUTES les réponses de sa question (identique pour tous)
    numbers, totals = {}, {}
    for i in {g[0] for g in groups.values()}:
        all_a = item_answers(items[i])
        for r, a in enumerate(all_a, 1):
            numbers[a["key"]], totals[a["key"]] = r, len(all_a)

    def _icon(us: list[dict]) -> str:
        if all(u["key"] in mine for u in us):
            return "✅"
        if all(u["key"] in ss.verdicts for u in us):
            return "🤖"
        return "◐" if any(u["key"] in ss.verdicts for u in us) else "⬜"

    def _label(j: int) -> str:
        i, us = groups[gkeys[j]]
        return (f"{_icon(us)} {j + 1}/{n} · [{items[i]['id']}] {items[i]['vignette'][:50]} — "
                f"{answer_label(us[0], blind, numbers[gkeys[j]], totals[gkeys[j]])}")

    labels = [_label(j) for j in range(n)]
    if ss.sync_nav or ss.get("nav_unit") not in labels:
        ss.nav_unit = labels[ss.uidx]
        ss.sync_nav = False

    def _sel() -> None:
        ss.uidx = labels.index(ss.nav_unit)
        ss.cur_key = gkeys[ss.uidx]

    c1, c2, c3 = st.columns([1, 6, 1])
    c1.button("◀ Précédente", on_click=_go, args=(ss.uidx - 1,), disabled=ss.uidx == 0,
              width="stretch")
    c2.selectbox("Réponse", labels, key="nav_unit", on_change=_sel,
                 label_visibility="collapsed")
    if queue:
        c3.button("🎲 Suivante", on_click=_next_q, width="stretch",
                  help="Tire au sort une réponse qui a encore besoin d'un avis")
    else:
        c3.button("Suivante ▶", on_click=_go, args=(ss.uidx + 1,), disabled=ss.uidx >= n - 1,
                  width="stretch")
    if queue and ss.pop("queue_done", False):
        st.success("🎉 Plus aucune réponse n'a besoin de votre avis pour l'instant (toutes ont "
                   f"{k_rep} validations ou ont été validées par vous).")
    st.caption("✅ validée par vous · 🤖 verdicts des juges disponibles · ◐ verdicts en cours · ⬜ à faire")

    i, gunits = groups[gkeys[ss.uidx]]
    item = items[i]
    ans = gunits[0]
    ss.cur_key = ans["akey"]
    if v and ss.get("lock_key") != (v, ans["akey"]):
        set_lock(v, ans["akey"])
        ss.lock_key = (v, ans["akey"])
    if queue:
        nval = len(counts.get(ans["akey"], ()))
        others = locked_by_others(v)
        st.caption(f"🎲 Attribution par tirage au sort · cette réponse a déjà {nval}/{_target(ans['akey'])} "
                   "validation(s)" + (" · ⚠️ un autre validateur l'a ouverte" if ans["akey"] in others
                                       else ""))
        if tiebreak and ans["akey"] in dis and v not in counts.get(ans["akey"], ()):
            # on ne dit pas sur quoi ils divergent, pour ne pas orienter le tiers avis
            st.info("⚖️ Tiers avis demandé : les validateurs précédents ne sont pas d'accord sur cette "
                    "réponse. Évaluez-la normalement, sans chercher à départager.")
    meta = item.get("meta", {})

    # --- Question et réponse ---------------------------------------------
    st.header(f"Question {item['id']}")
    if meta:
        st.caption(f"RFE {meta.get('rfe', '')} · formulation {meta.get('version', '')} · "
                   f"question {meta.get('qid', '')}")
    with st.container(border=True):
        st.markdown("**🏥 Question / vignette**")
        st.write(item["vignette"] or "*(vide)*")
    with st.container(border=True):
        st.markdown(f"**💬 {answer_label(ans, blind, numbers[ans['akey']], totals[ans['akey']])} "
                    "— réponse à évaluer**")
        st.write(ans["text"])
        sib = item_answers(item)
        if len(sib) > 1:
            marks = " ".join(("**▶%d**" if a["key"] == ans["akey"] else "✅%d"
                              if all(f"{a['key']}@@{m}" in mine for m in sel_j)
                              else "%d") % r for r, a in enumerate(sib, 1))
            st.caption(f"Les {len(sib)} réponses de cette question (▶ = celle-ci, ✅ = validée "
                       f"par vous) : {marks}")

    # --- Vérité / source ---------------------------------------------------
    src_key = f"src_{item['id']}"
    if src_key not in ss:
        ss[src_key] = item.get("solution", "")
    with st.expander("📚 Vérité (source transmise au juge)", expanded=not item.get("solution")):
        try:
            recos = parse_recos(THEMES[cfg["theme"]]["recos"])
        except Exception:  # noqa: BLE001
            recos = []
        if recos and not item.get("solution"):
            rlabels = [f"R{r.get('id', '?')} ({r.get('grade', '?')}/{r.get('accord', '?')}) — "
                       f"{str(r.get('texte', r.get('recommandation', '')))[:90]}" for r in recos]
            ri = st.selectbox("Recommandation du thème", range(len(recos)),
                              format_func=lambda j: rlabels[j], key=f"reco_{item['id']}")
            r = recos[ri]
            reco_txt = (f"{r.get('texte', r.get('recommandation', ''))} "
                        f"(R{r.get('id', '?')} — GRADE {r.get('grade', '?')}, accord {r.get('accord', '?')})")
            st.button("Utiliser comme source", key=f"use_{item['id']}",
                      on_click=lambda k=src_key, t=reco_txt: ss.__setitem__(k, t))
        st.text_area("Source (vide = mode sans source)", key=src_key, height=140)
    source = ss[src_key]

    # --- Verdicts des juges, brique par brique ------------------------------
    st.header("Verdicts des juges — validation" if len(gunits) > 1 else
              "Verdict du juge — validation")
    if not v:
        st.warning("Choisissez votre nom dans la barre latérale (« Je suis ») pour valider.")
    prevs = {}
    if v and not avis.empty:
        sel = avis[(avis["validateur"] == v) & (avis["reponse"].isin([u["key"] for u in gunits]))]
        prevs = {r["reponse"]: r for r in sel.to_dict("records")}
    refs = get_refs(ans["akey"], ans["text"], item.get("solution", ""))
    akey = ans["akey"]

    # en-têtes des juges (lancement / relance) ; panneaux prêts = juges ayant rendu un verdict
    panels = []
    cols = st.columns(len(gunits))
    for pos, (col, u) in enumerate(zip(cols, gunits)):
        with col:
            title = f"Juge {chr(65 + pos)}" if blind else f"Juge {short_judge(u['judge'])}"
            rec = judge_header(u, item, source, v, title)
            if rec is not None:
                prev = prevs.get(u["key"], {})
                if prev and prev.get("juge_timestamp") != rec.get("timestamp", ""):
                    st.caption("Ce verdict a changé depuis votre dernière validation : à revalider.")
                    prev = {}
                panels.append({"u": u, "rec": rec, "jv": rec["verdict"], "prev": prev, "col": pos,
                               "title": title, "tag": f"{u['key']}_{v}_{rec.get('timestamp', '')}",
                               "choices": {}})

    def _prev(col_name: str, opts: list):
        for pv in prevs.values():
            val = pv.get(col_name)
            try:
                val = int(float(val)) if opts and isinstance(opts[-1], int) else val
            except (TypeError, ValueError):
                continue
            if val in opts:
                return val
        return None

    def _idx(val, opts):
        return opts.index(val) if val in opts else None

    NOTE_OPTS = ["—"] + list(range(11))
    h_keys = {"ie_contexte": f"r_hctx_{akey}_{v}", "co_correct": f"r_hco_{akey}_{v}"}
    h_prev = {"ie_contexte": _prev("h_contexte", CTX_OPTS), "co_correct": _prev("h_conclusion_correcte", OUI_NON)}
    # valeur courante de l'avis humain (connue avant d'afficher les briques des juges)
    h = {k: ss.get(key, h_prev[k]) for k, key in h_keys.items()}

    def _brick(pn: dict, dim: str) -> None:
        jv, ch = pn["jv"], pn["choices"]
        d = jv.get(dim, {}) or {}
        with st.container(border=True):
            st.markdown(f"**{pn['title']}** — {d.get('score', '–')}/10")
            if d.get("comment"):
                st.markdown(f"> {d['comment']}")
            for k, pdim, field, label in PROPS:
                if pdim != dim:
                    continue
                jval = judge_value(jv, dim, field)
                if k in h:
                    st.markdown(f"Le juge dit : {label.lower()} → **{jval or '—'}**")
                    ch[k] = None if h[k] is None else ("Accord" if h[k] == jval else "Désaccord")
                    if h[k] is not None:
                        st.caption("✔️ Vous êtes d'accord avec ce juge." if ch[k] == "Accord"
                                   else "✖️ Vous n'êtes pas d'accord avec ce juge.")
                elif k in ("co_present", "co_complete"):
                    ch[k] = NON_DEMANDE
                else:
                    shown = {"Oui": "✅ Oui", "Non": "❌ Non"}.get(jval, jval or "—")
                    ch[k] = st.radio(f"{label} → **{shown}**", ACCORD,
                                     index=_idx(pn["prev"].get(f"accord_{k}"), ACCORD),
                                     horizontal=True, key=f"r_{k}_{pn['tag']}")

    def _row(dim: str) -> None:
        if not panels:
            return
        st.subheader(DIM_LABEL[dim])
        cs = st.columns(len(gunits))
        for pn in panels:
            with cs[pn["col"]]:
                _brick(pn, dim)

    notes = {}
    # 1. Éléments initiaux : briques des juges, puis avis et note du validateur
    _row("initial_elements")
    with st.container(border=True):
        st.markdown("🧑‍⚕️ **Votre avis — éléments initiaux**")
        a1, a2 = st.columns(2)
        h["ie_contexte"] = a1.radio("Le contexte clinique de la question est-il correctement analysé ?",
                                    CTX_OPTS, index=_idx(h_prev["ie_contexte"], CTX_OPTS),
                                    key=h_keys["ie_contexte"])
        if h["ie_contexte"] == "Aucun contexte":
            notes["ctx"] = ""  # rien à noter
            a2.caption("Pas de note : la question ne pose aucun contexte clinique.")
        else:
            notes["ctx"] = a2.select_slider("Votre note (0 = absent ou faux, 10 = parfait)", NOTE_OPTS,
                                            value=_prev("h_note_contexte", list(range(11))) if
                                            _prev("h_note_contexte", list(range(11))) is not None else "—",
                                            key=f"note_ctx_{akey}_{v}")
    # 2. Conclusion
    _row("conclusion")
    with st.container(border=True):
        st.markdown("🧑‍⚕️ **Votre avis — conclusion**")
        a1, a2 = st.columns(2)
        h["co_correct"] = a1.radio("La conclusion de la réponse est-elle correcte ?", OUI_NON,
                                   index=_idx(h_prev["co_correct"], OUI_NON), key=h_keys["co_correct"])
        notes["co"] = a2.select_slider("Votre note (0 = absente ou fausse, 10 = parfaite)", NOTE_OPTS,
                                       value=_prev("h_note_conclusion", list(range(11))) if
                                       _prev("h_note_conclusion", list(range(11))) is not None else "—",
                                       key=f"note_co_{akey}_{v}")
    # 3. Citation : briques des juges, puis références extraites de la réponse
    _row("citation")
    with st.container(border=True):
        draw_refs(refs)
    # 4. Synthèse de chaque juge : accord global et commentaire
    if panels:
        st.subheader("Synthèse des juges")
        cs = st.columns(len(gunits))
        for pn in panels:
            with cs[pn["col"]]:
                with st.container(border=True):
                    st.markdown(f"**{pn['title']}** : {pn['jv'].get('summary', '—')}")
                    pn["g"] = st.radio("Accord global avec ce juge", ACCORD,
                                       index=_idx(pn["prev"].get("accord_global"), ACCORD),
                                       horizontal=True, key=f"r_glob_{pn['tag']}")
                    pn["com"] = st.text_area("Commentaire", value=pn["prev"].get("commentaire", ""),
                                             key=f"com_{pn['tag']}", height=80)

    c1, c2 = st.columns(2)
    save = c1.button("💾 Enregistrer", type="primary", disabled=not v, key=f"save_{akey}_{v}")
    save_next = c2.button("💾 Enregistrer et suivante ▶", disabled=not v, key=f"savenext_{akey}_{v}")
    if save or save_next:
        if not panels:
            st.error("Aucun verdict à valider pour cette réponse.")
            return
        missing = []
        if h["ie_contexte"] is None:
            missing.append("contexte correctement analysé")
        if notes["ctx"] == "—":
            missing.append("votre note des éléments initiaux")
        if h["co_correct"] is None:
            missing.append("conclusion correcte")
        if notes["co"] == "—":
            missing.append("votre note de la conclusion")
        for pn in panels:
            missing += [f"{pn['title']} : {lab}" for k, _, _, lab in PROPS
                        if pn["choices"].get(k) is None and k not in h]
            if pn.get("g") is None:
                missing.append(f"{pn['title']} : accord global")
        if missing:
            st.error("Il reste à valider : " + ", ".join(missing) + ".")
            return
        meta = item.get("meta", {})
        for pn in panels:
            u, rec, jv = pn["u"], pn["rec"], pn["jv"]
            sc = jv.get("scores", {})
            row = {"timestamp": now_iso(), "validateur": v, "item_id": item["id"],
                   "reponse": u["key"], "condition": u["condition"], "modele_evalue": u["model"],
                   "variant": u.get("variant", ""), "expected_verdict": u.get("expected", ""),
                   "juge_model": rec.get("model", ""), "juge_origine": rec.get("origine", ""),
                   "juge_timestamp": rec.get("timestamp", ""),
                   "juge_score_ie": sc.get("initial_elements", ""),
                   "juge_score_conclusion": sc.get("conclusion", ""),
                   "juge_score_citation": sc.get("citation", ""),
                   "h_contexte": h["ie_contexte"], "h_conclusion_correcte": h["co_correct"],
                   "h_note_contexte": notes["ctx"], "h_note_conclusion": notes["co"],
                   "reponse_id": u["akey"], "rfe": meta.get("rfe", ""), "version": meta.get("version", ""),
                   "accord_global": pn["g"], "commentaire": pn["com"]}
            for k, dim, field, _ in PROPS:
                row[f"juge_{k}"] = judge_value(jv, dim, field)
                row[f"accord_{k}"] = (("Accord" if h[k] == row[f"juge_{k}"] else "Désaccord")
                                      if k in h else pn["choices"].get(k))
            append_avis(row)
        if len(panels) < len(gunits):
            st.warning("Validations enregistrées ; un juge n'a pas encore rendu son verdict.")
        if save_next:
            if queue:
                counts[akey].add(v)
                mine.update(u["key"] for u in gunits)
                _next_q()
            elif ss.uidx < n - 1:
                _go(ss.uidx + 1)
        st.rerun()


def _run_judge(u: dict, item: dict, source: str, v: str) -> None:
    with st.spinner("Le juge évalue la réponse… (passerelle LDH)"):
        try:
            verdict = judge(item["vignette"], u["text"], source, model=u["judge"], as_dict=True)
            save_verdict(u["key"], {"verdict": verdict, "source": source, "model": u["judge"],
                                    "timestamp": now_iso(), "origine": "appli"}, v or "anonyme")
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"Erreur du juge : {e}")


def judge_header(u: dict, item: dict, source: str, v: str, title: str) -> dict | None:
    """En-tête d'un juge : verdict disponible (retourné) ou bouton pour le lancer."""
    rec = st.session_state.verdicts.get(u["key"])
    st.markdown(f"### {title}")
    if rec is None:
        st.info("Verdict pas encore disponible (traitement par lot en cours ?).")
        if st.button("▶️ Lancer ce juge maintenant", key=f"judge_{u['key']}"):
            _run_judge(u, item, source, v)
        return None
    st.caption(f"{'Lot' if rec.get('origine') == 'lot' else 'Appli'} · "
               f"{rec.get('timestamp', '')[:16].replace('T', ' ')} UTC")
    with st.popover("🔁 Relancer"):
        st.caption("Le nouveau verdict remplace l'actuel pour TOUS les validateurs.")
        if st.button("Confirmer", key=f"judge_{u['key']}"):
            _run_judge(u, item, source, v)
    if rec.get("origine") == "appli" and rec.get("source", "") != source:
        st.caption("⚠️ La source a changé depuis ce verdict.")
    return rec


# ---------------------------------------------------------------------------
# Page : Configuration
# ---------------------------------------------------------------------------
IMPORT_EXTS = (".json", ".jsonl", ".csv", ".md", ".txt")


def _human_size(n: float) -> str:
    for unit in ("o", "Ko", "Mo", "Go"):
        if n < 1024:
            return f"{n:.0f} {unit}"
        n /= 1024
    return f"{n:.0f} To"


def folder_picker(key: str, start: pathlib.Path, exts: tuple = IMPORT_EXTS,
                  pick_file: bool = True) -> tuple[pathlib.Path, pathlib.Path | None]:
    """Explorateur des fichiers de la plateforme. Retourne (dossier courant, fichier choisi)."""
    ss = st.session_state
    root = pathlib.Path.home()
    dkey = f"{key}_dir"
    cur = pathlib.Path(ss.get(dkey, str(start)))
    if not cur.is_dir() or (cur != root and root not in cur.parents):
        cur = start if start.is_dir() else HERE

    def _set(p):
        ss[dkey] = str(p)

    def _enter(k=f"{key}_sub", base=cur):
        if ss.get(k) not in (None, "—"):
            ss[dkey] = str(base / ss[k])

    try:
        shown = "~/" + str(cur.relative_to(root)) if cur != root else "~"
    except ValueError:
        shown = str(cur)
    b1, b2, b3, b4 = st.columns([1, 1, 1, 5])
    b1.button("⬆ Parent", key=f"{key}_up", on_click=_set, args=(cur.parent,),
              disabled=cur == root or root not in cur.parents)
    b2.button("📁 public", key=f"{key}_pub", on_click=_set, args=(PUBLIC,), disabled=not PUBLIC.exists())
    b3.button("🏠 Accueil", key=f"{key}_home", on_click=_set, args=(root,))
    b4.markdown(f"📂 `{shown}`")
    try:
        entries = sorted(cur.iterdir(), key=lambda p: p.name.lower())
    except OSError as e:
        st.warning(f"Dossier illisible : {e}")
        return cur, None
    dirs = [p.name for p in entries if p.is_dir() and not p.name.startswith((".", "__"))]
    files = [p for p in entries if p.is_file() and p.suffix.lower() in exts]
    if dirs:
        k = f"{key}_sub"
        ss[k] = "—"
        st.selectbox(f"Ouvrir un sous-dossier ({len(dirs)})", ["—"] + dirs, key=k, on_change=_enter)
    if not pick_file:
        st.caption("Fichiers : " + (", ".join(p.name for p in files) or "aucun"))
        return cur, None
    if not files:
        st.caption("Aucun fichier importable ici (" + ", ".join(exts) + ").")
        return cur, None
    labels = [f"{p.name}  ·  {_human_size(p.stat().st_size)}" for p in files]
    j = st.radio(f"Fichiers ({len(files)})", range(len(files)), format_func=lambda x: labels[x],
                 key=f"{key}_file_{cur}")
    return cur, files[j]


def draw_configuration() -> None:
    ss = st.session_state
    cfg = ss.cfg
    st.header("⚙️ Configuration")
    st.caption(f"Partagée par toutes les instances (`{CONFIG_PATH}`) et rechargée dès qu'elle change. "
               "Une seule personne (l'organisateur) devrait la modifier. "
               "Chaque bloc a son bouton d'enregistrement.")

    # --- 1. Juge ----------------------------------------------------------
    with st.expander("🤖 Juge et évaluation", expanded=False):
        with st.form("form_juge"):
            models_txt = st.text_area(
                "Juges à comparer (un modèle par ligne)", value="\n".join(judges(cfg)), height=90,
                help="Chaque réponse est jugée par chacun de ces modèles ; chaque verdict est "
                     f"validé séparément. Défaut : {DEFAULT_MODEL}")
            avail = gateway_models()
            if avail:
                st.caption("Modèles disponibles sur la passerelle : "
                           + ", ".join(f"`{m}`" for m in avail))
            theme = st.selectbox("Thème RFE (recommandations proposées si une question n'a pas de vérité)",
                                 list(THEMES), index=list(THEMES).index(cfg["theme"]))
            masquer_sys = st.checkbox("Masquer aux validateurs le type de réponse, le modèle évalué "
                                      "et le juge",
                                      value=bool(cfg.get("masquer_systeme", True)))
            ordre = st.checkbox("Ordre de passage différent pour chaque validateur (évite que "
                                "tous ouvrent la même réponse en même temps)",
                                value=bool(cfg.get("ordre_par_validateur", True)))
            par_rep = st.number_input(
                "Validateurs par réponse visés (0 = chaque validateur voit toutes les réponses)", 0, 20,
                int(cfg.get("par_reponse") or 0),
                help="2 ou 3 permettent de mesurer l'accord inter-validateurs.")
            file_att = st.checkbox(
                "Attribution dynamique par tirage au sort (recommandé) : chaque validateur reçoit "
                "une réponse tirée au sort parmi celles qui ont le moins de validations, en priorité "
                "celles déjà vues par un autre ; une réponse ouverte par quelqu'un n'est pas proposée "
                "à un autre. Décoché : répartition fixe entre validateurs.",
                value=bool(cfg.get("file_attente", True)))
            tiers = st.checkbox(
                "Tiers avis automatique : si les validateurs d'une réponse ne sont pas d'accord "
                "(contexte, conclusion, citation ou accord global), la réponse est proposée en priorité "
                "à un validateur de plus.", value=bool(cfg.get("tiers_avis", True)))
            if st.form_submit_button("💾 Enregistrer", type="primary"):
                js = list(dict.fromkeys(x.strip() for x in models_txt.splitlines() if x.strip()))
                js = js or [DEFAULT_MODEL]
                miss = [m for m in js if avail and m not in avail]
                if miss:
                    st.warning("Pas (encore) sur la passerelle : " + ", ".join(miss)
                               + " — ses verdicts échoueront tant qu'il n'est pas disponible.")
                cfg.update(juges=js, model=js[0], theme=theme,
                           masquer_systeme=masquer_sys, par_reponse=int(par_rep),
                           ordre_par_validateur=ordre, file_attente=file_att,
                           tiers_avis=tiers)
                save_config(cfg)
                st.success("Enregistré.")
        st.caption(f"Passerelle : `{os.environ.get('OPENAI_BASE_URL', '(non définie)')}`")

    # --- 2. Validateurs -------------------------------------------------
    with st.expander("🧑‍⚕️ Validateurs humains", expanded=not cfg["validateurs"]):
        with st.form("form_validateurs"):
            ed = st.data_editor(pd.DataFrame({"validateur": cfg["validateurs"]}, dtype=str),
                                num_rows="dynamic", width="stretch",
                                key=f"ed_val_{ss.editor_ver}")
            if st.form_submit_button("💾 Enregistrer les validateurs", type="primary"):
                names = []
                for x in ed["validateur"].fillna("").astype(str):
                    if x.strip() and x.strip() not in names:
                        names.append(x.strip())
                cfg["validateurs"] = names
                save_config(cfg)
                ss.editor_ver += 1
                st.rerun()

    # --- 3. Jeu du datathon ---------------------------------------------
    with st.expander("📦 Charger le jeu du datathon (questions + vérité + réponses)",
                     expanded=not cfg["items"]):
        st.caption("Dossier contenant `questions_verite.jsonl` et les fichiers de réponses "
                   "(`llm_answers.jsonl`, `llm_answers_rag.jsonl`, `synthetic_answers.jsonl`).")
        folder, _ = folder_picker("ds", DATASET_DIR if DATASET_DIR.exists() else PUBLIC, pick_file=False)
        if not (folder / "questions_verite.jsonl").exists():
            st.info("Ouvrez le dossier qui contient `questions_verite.jsonl`.")
        else:
            mt = tuple(p.stat().st_mtime for p in sorted(folder.glob("*.json*")))
            info = scan_dataset(str(folder), mt)
            st.write(f"**{info['questions']} questions** · réponses : " + ", ".join(
                f"{COND_LABEL[c]} {n}" for c, n in info["n"].items()))
            c1, c2 = st.columns(2)
            conds = c1.multiselect("Types de réponse (condition)", list(info["n"]), default=list(info["n"]),
                                   format_func=lambda c: COND_LABEL[c], key="ds_conds")
            rfes = c2.multiselect("RFE", info["rfe"], default=info["rfe"], key="ds_rfes")
            versions = c1.multiselect("Formulations (version)", info["version"],
                                      default=info["version"], key="ds_versions")
            all_models = sorted({m for c in conds for m in info["models"].get(c, [])})
            models = c2.multiselect("Modèles évalués (model)", all_models, default=all_models,
                                    key="ds_models")
            per_q = st.number_input("Réponses par question (0 = toutes celles sélectionnées ; sinon "
                                    "tirage au sort reproductible)", 0, 50, 0, key="ds_perq")
            preview = load_dataset(folder, conds, rfes, versions, models, int(per_q) or None)
            n_q = len(preview)
            n_a = sum(len(it["answers"]) for it in preview)
            nj = len(judges(cfg))
            st.info(f"Sélection : **{n_q} questions**, **{n_a} réponses** "
                    f"({n_a / max(1, n_q):.0f} par question) × {nj} juge(s) = "
                    f"**{n_a * nj} verdicts** à valider.")
            mode = st.radio("Mode", ["Remplacer le lot", "Ajouter au lot"], horizontal=True, key="ds_mode")
            if st.button("📦 Charger cette sélection", type="primary", disabled=not n_a):
                new = preview
                base = [] if mode.startswith("Remplacer") else cfg["items"]
                known = {it["id"]: it for it in base}
                for it in new:  # même question déjà présente : on fusionne les réponses
                    if it["id"] in known:
                        have = {a["key"] for a in known[it["id"]]["answers"]}
                        known[it["id"]]["answers"] += [a for a in it["answers"] if a["key"] not in have]
                    else:
                        base.append(it)
                cfg["items"] = normalize_items(base)
                save_config(cfg)
                ss.editor_ver += 1
                ss.uidx, ss.sync_nav, ss.cur_key = 0, True, None
                st.rerun()

    # --- 4. Import libre --------------------------------------------------
    with st.expander("📥 Autre import (document Q&R, JSON/JSONL, CSV)", expanded=False):
        src = st.radio("Origine", ["Explorateur LibreDataHub", "Questions du thème", "Fichier téléversé"],
                       horizontal=True, key="imp_src")
        raw, fname = "", ""
        if src == "Explorateur LibreDataHub":
            _, path = folder_picker("exp", PUBLIC if PUBLIC.exists() else HERE)
            if path is not None:
                fname = path.name
                try:
                    raw = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError) as e:
                    st.error(f"Lecture impossible : {e}")
        elif src == "Questions du thème":
            path = THEMES[cfg["theme"]]["qa"]
            fname = path.name
            raw = path.read_text(encoding="utf-8") if path.exists() else ""
            if not raw:
                st.warning(f"Fichier introuvable : `{path}`")
        else:
            up = st.file_uploader("Fichier", type=["json", "jsonl", "csv", "txt", "md"], key="imp_upload")
            if up is not None:
                raw, fname = up.read().decode("utf-8"), up.name
        fmts = ["Document Q&R", "JSON / JSONL", "CSV"]
        guess = 1 if ".json" in fname else 2 if fname.endswith(".csv") else 0
        fmt = st.radio("Format", fmts, index=guess, horizontal=True, key=f"imp_fmt_{fname}")
        st.caption("Q&R : les réponses du document deviennent la réponse A. JSON/CSV : champs "
                   "`id`, `vignette`/`question`, `reponse_a`/`answer`, `reponse_b`, `solution`/`gold`.")
        mode = st.radio("Mode", ["Ajouter au lot", "Remplacer le lot"], horizontal=True, key="imp_mode")
        if st.button("📥 Importer", disabled=not raw, type="primary"):
            try:
                new = parse_qa_text(raw) if fmt == "Document Q&R" else parse_records(
                    raw, "CSV" if fmt == "CSV" else "JSON")
            except Exception as e:  # noqa: BLE001
                st.error(f"Lecture impossible : {e}")
                new = []
            if new:
                base = [] if mode.startswith("Remplacer") else cfg["items"]
                cfg["items"] = normalize_items(base + new)
                save_config(cfg)
                ss.editor_ver += 1
                ss.uidx, ss.sync_nav, ss.cur_key = 0, True, None
                st.rerun()
            else:
                st.warning("Aucune question détectée.")

    # --- 5. Tableau des questions -------------------------------------------
    st.subheader("📝 Questions du lot")
    items = cfg["items"]
    st.caption("Vous pouvez corriger la question ou la vérité, et saisir des réponses manuelles "
               "(A, B). Les réponses importées sont comptées dans la dernière colonne et conservées.")
    with st.form("form_items"):
        df = pd.DataFrame([{**{c: it[c] for c in TABLE_COLS},
                            "reponses_importees": len(it["answers"])} for it in items],
                          columns=TABLE_COLS + ["reponses_importees"])
        ed = st.data_editor(
            df, num_rows="dynamic", width="stretch", hide_index=True,
            key=f"ed_items_{ss.editor_ver}", disabled=["reponses_importees"],
            column_config={
                "id": st.column_config.TextColumn("id", width="small"),
                "vignette": st.column_config.TextColumn("Question / vignette", width="large"),
                "reponse_a": st.column_config.TextColumn("Réponse A (manuelle)", width="medium"),
                "reponse_b": st.column_config.TextColumn("Réponse B (manuelle)", width="small"),
                "solution": st.column_config.TextColumn("Vérité (source du juge)", width="large"),
                "reponses_importees": st.column_config.NumberColumn("Réponses importées", width="small"),
            },
        )
        if st.form_submit_button("✅ Valider et enregistrer", type="primary"):
            by_id = {it["id"]: it for it in items}
            rows = []
            for r in ed.fillna("").to_dict("records"):
                old = by_id.get(str(r.get("id", "")).strip(), {})
                rows.append({**{c: r.get(c, "") for c in TABLE_COLS},
                             "answers": old.get("answers", []), "meta": old.get("meta", {})})
            cfg["items"] = normalize_items(rows)
            save_config(cfg)
            ss.editor_ver += 1
            ss.sync_nav = True
            st.rerun()

    units = all_units(cfg)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Questions", len(items))
    c2.metric("Réponses", sum(len(item_answers(it)) for it in items))
    c3.metric("Juges", len(judges(cfg)))
    c4.metric("Verdicts à valider", len(units))
    if units:
        by_cond = defaultdict(int)
        for _, a in units:
            by_cond[COND_LABEL.get(a["condition"], a["condition"])] += 1
        st.caption(" · ".join(f"{k} : {v}" for k, v in by_cond.items()))
        st.button("▶ Commencer l'évaluation", on_click=go_page, args=("Évaluation",))


# ---------------------------------------------------------------------------
# Page : Agrégation
# ---------------------------------------------------------------------------
def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    return None if pe == 1 else (po - pe) / (1 - pe)


def draw_aggregation(avis_all: pd.DataFrame) -> None:
    st.header("📊 Agrégation")
    ss = st.session_state
    df = latest_avis(avis_all)

    # --- Juge seul : résultats par type et par modèle -------------------
    st.subheader("Verdicts des juges par type de réponse et par modèle")
    rows = []
    for i, a in all_units(ss.cfg):
        rec = ss.verdicts.get(a["key"])
        if rec and rec.get("verdict"):
                v = rec["verdict"]
                rows.append({"juge": short_judge(a["judge"]),
                             "type": COND_LABEL.get(a["condition"], a["condition"]), "modele": a["model"],
                             "version": ss.cfg["items"][i].get("meta", {}).get("version", ""),
                             "score_conclusion": v["scores"]["conclusion"],
                             "conclusion_correcte": bool(v["conclusion"]["correct"]),
                             "source_citee": bool(v["citation"]["relevant_source_cited"]),
                             "attendu": a.get("expected", "")})
    if rows:
        jd = pd.DataFrame(rows)
        tab = (jd.groupby(["juge", "type", "version", "modele"])
                 .agg(n=("score_conclusion", "size"), score_conclusion=("score_conclusion", "mean"),
                      conclusion_correcte_pct=("conclusion_correcte", "mean"),
                      source_citee_pct=("source_citee", "mean"))
                 .reset_index())
        for c in ("conclusion_correcte_pct", "source_citee_pct"):
            tab[c] = (100 * tab[c]).round(1)
        tab["score_conclusion"] = tab["score_conclusion"].round(1)
        st.dataframe(tab, hide_index=True, width="stretch")
        syn = jd[jd["attendu"] != ""]
        if not syn.empty:
            checks = {"non_concordant": lambda r: not r["conclusion_correcte"],
                      "concordant_mal_source": lambda r: not r["source_citee"]}
            out = []
            for (k, f), jg in itertools.product(checks.items(), sorted(syn["juge"].unique())):
                sub = syn[(syn["attendu"] == k) & (syn["juge"] == jg)]
                if len(sub):
                    out.append({"juge": jg, "réponse fausse": EXPECTED_LABEL[k], "n": len(sub),
                                "erreur détectée par le juge (%)":
                                    round(100 * sub.apply(f, axis=1).mean(), 1)})
            if out:
                st.caption("Réponses synthétiques : le juge repère-t-il l'erreur introduite ?")
                st.dataframe(pd.DataFrame(out), hide_index=True, width="stretch")
    else:
        st.caption("Aucun verdict du juge pour le lot (lancez batch_juge.py ou le juge depuis "
                   "l'évaluation).")

    if df.empty:
        st.info("Aucune validation humaine enregistrée pour le moment.")
        return
    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Validations", len(df))
    c2.metric("Validateurs", df["validateur"].nunique())
    c3.metric("Réponses validées", df["reponse"].nunique())
    c4.metric("Accord global", f"{100 * (df['accord_global'] == 'Accord').mean():.0f} %")

    df = df.assign(juge=df["juge_model"].map(short_judge))
    juges_vus = sorted(df["juge"].unique())
    if len(juges_vus) > 1:
        st.subheader("Comparaison des juges")
        g0 = df.copy()
        acc0 = g0[[f"accord_{k}" for k, *_ in PROPS]]
        g0["props"] = acc0.eq("Accord").sum(axis=1) / acc0.isin(ACCORD).sum(axis=1).replace(0, float("nan"))
        g0["global"] = g0["accord_global"] == "Accord"
        g0["concl"] = (g0["accord_co_correct"] == "Accord").where(g0["accord_co_correct"].isin(ACCORD))
        g0["ctx"] = (g0["accord_ie_contexte"] == "Accord").where(g0["accord_ie_contexte"].isin(ACCORD))
        cmp_ = (g0.groupby("juge").agg(verdicts_valides=("global", "size"),
                                       accord_global_pct=("global", "mean"),
                                       contexte_accord_pct=("ctx", "mean"),
                                       conclusion_correcte_accord_pct=("concl", "mean"),
                                       propositions_acceptees_pct=("props", "mean")).reset_index())
        for c in cmp_.columns[2:]:
            cmp_[c] = (100 * cmp_[c]).round(1)
        st.dataframe(cmp_, hide_index=True, width="stretch")
        st.caption("Sur les mêmes réponses, le meilleur juge est celui avec qui les validateurs "
                   "sont le plus souvent d'accord.")

    notes = df.copy()
    for c in ("h_note_contexte", "h_note_conclusion", "juge_score_ie", "juge_score_conclusion"):
        notes[c] = pd.to_numeric(notes[c], errors="coerce")
    rows = []
    for jg, sub in notes.groupby("juge"):
        for dim, hc, jc in [("Éléments initiaux", "h_note_contexte", "juge_score_ie"),
                            ("Conclusion", "h_note_conclusion", "juge_score_conclusion")]:
            x = sub[[hc, jc]].dropna()
            if len(x):
                hj = x[jc] / 10  # score juge 0-100 -> 0-10
                rows.append({"juge": jg, "dimension": dim, "n": len(x),
                             "note humaine moy.": round(x[hc].mean(), 1),
                             "note juge moy.": round(hj.mean(), 1),
                             "écart absolu moyen": round((x[hc] - hj).abs().mean(), 1),
                             "corrélation (Spearman)": round(x[hc].corr(hj, method="spearman"), 2)
                             if len(x) > 2 else None})
    if rows:
        st.subheader("Notes humaines (synthèse) et notes des juges")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Échelle 0-10. Plus l'écart est faible et la corrélation forte, plus le juge "
                   "note comme les humains.")

    st.subheader("Accord avec chaque proposition du juge")
    rows = []
    for (k, _, _, label), jg in itertools.product(PROPS, juges_vus):
        sub = df[df[f"accord_{k}"].isin(ACCORD) & (df["juge"] == jg)]
        if not len(sub):
            continue
        ok = sub[f"accord_{k}"] == "Accord"
        r = {"juge": jg, "proposition": label, "n": len(sub), "accord (%)": round(100 * ok.mean(), 1)}
        for jval in ("Oui", "Non") + (("Aucun contexte",) if k == "ie_contexte" else ()):
            m = sub[f"juge_{k}"] == jval
            r[f"accord quand le juge dit {jval} (%)"] = round(100 * ok[m].mean(), 1) if m.any() else None
        rows.append(r)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Les propositions non demandées au validateur sont exclues des calculs. "
               "Vérité humaine = proposition du juge si accord, son contraire si désaccord. "
               "« Accord quand le juge dit Non » ≈ spécificité de détection des défauts.")

    st.subheader("Accord par juge, condition, version et modèle évalué")
    g = df.copy()
    g["type"] = g["condition"].map(lambda c: COND_LABEL.get(c, c))
    g["global"] = g["accord_global"] == "Accord"
    acc = g[[f"accord_{k}" for k, *_ in PROPS]]
    g["props"] = acc.eq("Accord").sum(axis=1) / acc.isin(ACCORD).sum(axis=1).replace(0, float("nan"))
    t = (g.groupby(["juge", "type", "version", "modele_evalue"])
          .agg(n=("global", "size"), accord_global_pct=("global", "mean"),
               propositions_acceptees_pct=("props", "mean"))
          .reset_index())
    for c in ("accord_global_pct", "propositions_acceptees_pct"):
        t[c] = (100 * t[c]).round(1)
    st.dataframe(t, hide_index=True, width="stretch")

    dis = disagreements(df)
    if dis:
        st.subheader("Désaccords entre validateurs et tiers avis")
        cnt = validation_counts(df)
        k = int(ss.cfg.get("par_reponse") or 2)
        rows = []
        for rid, reasons in dis.items():
            g = df[(df["reponse_id"] == rid) | (df["reponse"].str.split("@@").str[0] == rid)]
            per_val = g.drop_duplicates("validateur")
            maj = {}
            for col, lab in (("h_contexte", "contexte"), ("h_conclusion_correcte", "conclusion")):
                vc = per_val[col][per_val[col] != ""].value_counts()
                if len(vc) and (len(vc) == 1 or vc.iloc[0] > vc.iloc[1]):
                    maj[lab] = vc.index[0]
            n = len(cnt.get(rid, ()))
            rows.append({"réponse": rid, "points de désaccord": ", ".join(reasons), "validations": n,
                         "statut": "tiers avis fait" if n >= k + 1 else "tiers avis en attente",
                         "majorité contexte": maj.get("contexte", "—"),
                         "majorité conclusion": maj.get("conclusion", "—")})
        tab = pd.DataFrame(rows).sort_values(["statut", "validations"], ascending=[False, True])
        st.dataframe(tab, hide_index=True, width="stretch")
        st.caption(f"{len(rows)} réponses avec désaccord · {sum(r['validations'] >= k + 1 for r in rows)} "
                   "départagées par un tiers avis. Les notes 0-10 ne comptent pas comme désaccord.")
        st.download_button("⬇️ Télécharger les désaccords (CSV)", tab.to_csv(index=False).encode("utf-8"),
                           file_name="desaccords_validateurs.csv", mime="text/csv")

    st.subheader("Accord entre validateurs")
    vals = sorted(df["validateur"].unique())
    if len(vals) < 2:
        st.caption("Il faut au moins deux validateurs ayant validé les mêmes réponses.")
    else:
        rows = []
        for v1, v2 in itertools.combinations(vals, 2):
            a = df[df["validateur"] == v1].set_index("reponse")
            b = df[df["validateur"] == v2].set_index("reponse")
            # mêmes réponses ET même verdict du juge
            common = [r for r in a.index.intersection(b.index)
                      if a.loc[r, "juge_timestamp"] == b.loc[r, "juge_timestamp"]]
            for k, _, _, label in PROPS + [("global", "", "", "Accord global")]:
                x, y = a.loc[common, f"accord_{k}"], b.loc[common, f"accord_{k}"]
                ok = x.isin(ACCORD) & y.isin(ACCORD)
                if ok.sum():
                    kap = cohen_kappa(list(x[ok]), list(y[ok]))
                    rows.append({"paire": f"{v1} / {v2}", "proposition": label, "n": int(ok.sum()),
                                 "concordance (%)": round(100 * (x[ok] == y[ok]).mean(), 1),
                                 "kappa": None if kap is None else round(kap, 2)})
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.caption("Aucune réponse validée en commun (sur le même verdict) pour l'instant.")

    with st.expander("Désaccords commentés", expanded=False):
        dis = df[(df["accord_global"] == "Désaccord") | (df["commentaire"] != "")]
        st.dataframe(dis[["validateur", "item_id", "modele_evalue", "accord_global", "commentaire"]],
                     hide_index=True, width="stretch")

    with st.expander("Table des validations (dernière par validateur)", expanded=False):
        st.dataframe(df, width="stretch")
        st.download_button("⬇️ Télécharger toutes les validations (CSV)",
                           avis_all.to_csv(index=False).encode("utf-8"),
                           file_name="avis_humains.csv", mime="text/csv")


# ---------------------------------------------------------------------------
# Page : Aide
# ---------------------------------------------------------------------------
def draw_help() -> None:
    st.header("❓ Aide")
    st.markdown("""
### Principe
Chaque **question** porte sa **vérité** (gold), transmise au juge comme source.
Elle a plusieurs **réponses à évaluer** : sans contexte, avec RAG, ou synthétiques
(volontairement fausses : erreur factuelle, fausse citation, vague, incomplète).
Le juge (JugeV1) note chaque réponse ; chaque validateur humain valide ensuite,
**une à une**, les propositions du juge (accord / désaccord) et donne un accord global.

### Workflow
1. **Configuration** : déclarer les validateurs, puis « Charger le jeu du
   datathon » (choisir le dossier, les types de réponse, les modèles, et
   éventuellement un nombre de réponses par question tirées au sort).
2. **Juge** : soit `python3 batch_juge.py` dans le terminal (tout le lot, verdicts
   repris automatiquement par l'appli), soit le bouton « Lancer le juge ».
3. **Évaluation** : choisir son nom, filtrer si besoin, parcourir les réponses,
   marquer Accord / Désaccord sur chaque proposition du juge, « Enregistrer et suivante ».
4. **Agrégation** : résultats du juge par type et par modèle, détection des
   réponses fausses, accord humain/juge et entre validateurs.

### Plusieurs validateurs en même temps
Chaque participant lance sa propre instance de l'appli. Toutes lisent et écrivent dans
le même dossier partagé du projet (`public/demo_judge/partage`, voir la barre latérale) :
- la configuration (lot, validateurs) est commune ; seul l'organisateur la modifie ;
- chaque validateur écrit ses validations dans **son propre fichier** (`avis/`), donc pas
  de conflit d'écriture ; l'agrégation lit tous les fichiers ;
- les verdicts du juge sont communs : lancez de préférence `batch_juge.py` une fois pour
  tout le lot, pour que tous valident le même verdict ;
- « Validateurs par réponse » répartit automatiquement les réponses (ex. 2 = chaque réponse
  est vue par 2 validateurs, ce qui permet de calculer l'accord inter-validateurs).

### Aveugle
Par défaut, le type de réponse et le modèle évalué sont masqués aux validateurs.
""")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="LLM as a Judge — SFAR", page_icon="🧪",
                       layout="wide", initial_sidebar_state="expanded")
    init_session()
    avis = load_avis()
    draw_sidebar(latest_avis(avis))
    page = st.session_state.nav_page
    if page == "Évaluation":
        draw_evaluation(avis)
    elif page == "Configuration":
        draw_configuration()
    elif page == "Agrégation":
        draw_aggregation(avis)
    else:
        draw_help()


main()
