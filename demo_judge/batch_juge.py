"""Évaluation en lot, par JugeV1, des réponses du datathon (cas complexes).

Pour chaque réponse (sans contexte, RAG, synthétique), le juge reçoit la
question, la réponse et la vérité (`gold` de questions_verite.jsonl) comme
SOURCE. Les verdicts sont ajoutés au fil de l'eau dans verdicts_batch.jsonl :
un arrêt n'est pas grave, une relance reprend là où le script s'est arrêté
(les réponses déjà jugées sans erreur sont sautées).

Le plus simple : juger exactement le lot chargé dans l'appli, avec les juges
déclarés dans l'appli (Configuration) :
    python3 batch_juge.py --lot --dry-run        # compte ce qui reste à juger
    python3 batch_juge.py --lot --per-group 2    # pilote : 2 réponses par groupe
    python3 batch_juge.py --lot --workers 4      # tout le reste
    python3 batch_juge.py --summary              # tableau de synthèse (+ CSV)
    python3 batch_juge.py --lot --refs           # pré-calcule les références citées (aide
                                                 # à la validation de la citation)

Sans --lot : tout le jeu du datathon, filtrable (--conditions, --versions,
--modeles) ; juges choisis par --juges (défaut : celui de JugeV1).
Les verdicts sont écrits dans public/demo_judge/partage/verdicts_batch.jsonl,
lu automatiquement par toutes les instances de l'appli.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import pathlib
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
for _p in (HERE.parent, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DATA = PROJECT / "public" / "datathon-sfar-cas_complexes" / "answers" / "generated"
SHARED = PROJECT / "public" / "demo_judge" / "partage"
SOURCES = {
    "sans_contexte": "llm_answers.jsonl",
    "rag": "llm_answers_rag.jsonl",
    "synthetique": "synthetic_answers.jsonl",
}
ALT = {"synthetique": "synthetic_answers.jsonl.json"}


def read_jsonl(path: pathlib.Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_units(data_dir: pathlib.Path, conditions: list[str]) -> list[dict]:
    gold = {(q["rfe"], q["version"], q["qid"]): q for q in read_jsonl(data_dir / "questions_verite.jsonl")}
    units = []
    for cond in conditions:
        path = data_dir / SOURCES[cond]
        if not path.exists() and cond in ALT:
            path = data_dir / ALT[cond]
        if not path.exists():
            continue
        for a in read_jsonl(path):
            key = (a["rfe"], a["version"], a["qid"])
            variant = a.get("variant") or a.get("mode") or ""
            units.append({
                "unit_id": "|".join([cond, a["rfe"], a["version"], str(a["qid"]), a["model"], variant]),
                "condition": cond, "rfe": a["rfe"], "version": a["version"], "qid": a["qid"],
                "model": a["model"], "variant": variant,
                "expected_verdict": a.get("expected_verdict", ""),
                "question": a["question"], "answer": a.get("answer") or "",
                "gold": gold[key]["gold"] if key in gold else "",
            })
    return units


def load_lot(config: pathlib.Path) -> tuple[list[dict], list[str]]:
    """Réponses et juges du lot chargé dans l'appli (config partagée)."""
    cfg = json.loads(config.read_text(encoding="utf-8"))
    units = []
    for it in cfg.get("items", []):
        meta = it.get("meta", {})
        for a in it.get("answers", []):
            units.append({
                "unit_id": a["key"], "condition": a["condition"], "rfe": meta.get("rfe", ""),
                "version": meta.get("version", ""), "qid": meta.get("qid", ""),
                "model": a["model"], "variant": a.get("variant", ""),
                "expected_verdict": a.get("expected", ""),
                "question": it.get("vignette", ""), "answer": a.get("text", ""),
                "gold": it.get("solution", ""),
            })
    juges = [m for m in cfg.get("juges") or [] if m] or [cfg.get("model")]
    return units, [m for m in juges if m]


def current_format(r: dict) -> bool:
    """Verdict au format actuel de JugeV1 (analyse du contexte oui/non/aucun_contexte) ?"""
    return "context_analysis" in ((r.get("verdict") or {}).get("initial_elements") or {})


def done_ids(out: pathlib.Path) -> set[tuple[str, str]]:
    """Verdicts déjà faits ; ceux de l'ancien format (avant l'analyse du contexte) sont à refaire."""
    if not out.exists():
        return set()
    return {(r["unit_id"], r.get("judge_model", "")) for r in read_jsonl(out)
            if not r.get("error") and current_format(r)}


def summary(out: pathlib.Path) -> None:
    rows = {}
    for r in read_jsonl(out):
        if not r.get("error") and current_format(r):
            rows[(r["unit_id"], r.get("judge_model", ""))] = r   # dernier verdict valide
    if not rows:
        print("Aucun verdict.")
        return
    groups = defaultdict(list)
    for r in rows.values():
        groups[(r.get("judge_model", ""), r["condition"], r["model"])].append(r)
    table = []
    for (jm, cond, model), rs in sorted(groups.items()):
        n = len(rs)
        mean = lambda k: round(sum(x["verdict"]["scores"][k] for x in rs) / n, 1)  # noqa: E731
        pct = lambda d, k: round(100 * sum(bool(x["verdict"][d][k]) for x in rs) / n, 1)  # noqa: E731
        table.append({
            "juge": jm, "condition": cond, "modele": model, "n": n,
            "contexte_oui_%": round(100 * sum(x["verdict"]["initial_elements"]["context_analysis"] == "oui"
                                              for x in rs) / n, 1),
            "score_initiaux": mean("initial_elements"), "score_conclusion": mean("conclusion"),
            "score_citation": mean("citation"),
            "conclusion_correcte_%": pct("conclusion", "correct"),
            "conclusion_complete_%": pct("conclusion", "complete"),
            "source_citee_%": pct("citation", "relevant_source_cited"),
        })
    cols = list(table[0])
    print("\t".join(cols))
    for t in table:
        print("\t".join(str(t[c]) for c in cols))
    csv_path = out.with_name("synthese_batch.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(table)
    print(f"\nSynthèse écrite dans {csv_path}")

    # Réponses synthétiques : le juge détecte-t-il l'erreur attendue ?
    checks = {
        "non_concordant": lambda v: not v["conclusion"]["correct"],
        "concordant_mal_source": lambda v: not v["citation"]["relevant_source_cited"],
        "partiel": lambda v: not v["conclusion"]["complete"],
        "non_evaluable": lambda v: not (v["conclusion"]["correct"] and v["conclusion"]["complete"]),
    }
    syn = defaultdict(list)
    for r in rows.values():
        if r["condition"] == "synthetique" and r.get("expected_verdict") in checks:
            syn[(r.get("judge_model", ""), r["expected_verdict"])].append(
                checks[r["expected_verdict"]](r["verdict"]))
    if syn:
        print("\nRéponses synthétiques : erreur détectée par le juge")
        for (jm, k), v in sorted(syn.items()):
            print(f"  {jm:28s} {k:24s} {sum(v)}/{len(v)} ({round(100 * sum(v) / len(v))} %)")


def extract_all_refs(units: list[dict], path: pathlib.Path, workers: int, dry: bool) -> None:
    import citations
    cache = citations.load_cache(path)
    seen, todo = set(), []
    for u in units:
        if u["unit_id"] not in cache and u["unit_id"] not in seen:
            seen.add(u["unit_id"])
            todo.append(u)
    print(f"Références : {len(units) - len(todo)} réponses déjà traitées, {len(todo)} à extraire.")
    if dry or not todo:
        return
    lock = threading.Lock()

    def run(u):
        try:
            refs = citations.extract_refs(u["answer"], u["gold"])
        except Exception as e:  # noqa: BLE001
            return u, f"{type(e).__name__}: {e}"
        with lock:
            citations.append_cache(path, u["unit_id"], refs)
        return u, ""

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (u, err) in enumerate(ex.map(run, todo), 1):
            if err:
                print(f"  erreur {u['unit_id']} : {err[:150]}")
            if i % 10 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}", flush=True)
    print(f"Terminé : {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    ap.add_argument("--out", type=pathlib.Path, default=SHARED / "verdicts_batch.jsonl")
    ap.add_argument("--lot", action="store_true",
                    help="juger le lot chargé dans l'appli, avec les juges de l'appli")
    ap.add_argument("--config", type=pathlib.Path, default=SHARED / "config_eval.json")
    ap.add_argument("--conditions", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    ap.add_argument("--versions", nargs="+", help="ex. v3_acronymes")
    ap.add_argument("--modeles", nargs="+", help="ne juger que ces modèles évalués")
    ap.add_argument("--juges", nargs="+", help="modèles juges à comparer")
    ap.add_argument("--per-group", type=int, help="au plus N réponses par (condition, modèle)")
    ap.add_argument("--limit", type=int, help="au plus N réponses au total")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--judge-model", default=None, help="(ancien) un seul modèle juge")
    ap.add_argument("--refs", action="store_true",
                    help="extraire les références citées par chaque réponse (cache partagé)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()

    if args.summary:
        summary(args.out)
        return

    from JugeV1 import judge, DEFAULT_MODEL
    if args.lot:
        if not args.config.exists():
            sys.exit(f"Configuration introuvable : {args.config} (chargez d'abord un lot dans l'appli)")
        units, juges = load_lot(args.config)
    else:
        units, juges = load_units(args.data, args.conditions), []
        if args.versions:
            units = [u for u in units if u["version"] in args.versions]
    if args.modeles:
        units = [u for u in units if u["model"] in args.modeles]
    juges = args.juges or ([args.judge_model] if args.judge_model else juges) or [DEFAULT_MODEL]
    if args.refs:
        extract_all_refs(units, args.out.parent / "references.jsonl", args.workers, args.dry_run)
        return
    out_dir = args.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    done = done_ids(args.out)
    tasks = [(u, m) for m in juges for u in units]
    todo = [(u, m) for u, m in tasks if (u["unit_id"], m) not in done]
    if args.per_group:
        seen = defaultdict(int)
        kept = []
        for u, m in todo:
            g = (m, u["condition"], u["model"])
            if seen[g] < args.per_group:
                seen[g] += 1
                kept.append((u, m))
        todo = kept
    if args.limit:
        todo = todo[: args.limit]
    print(f"Juges : {', '.join(juges)}")
    print(f"{len(units)} réponses × {len(juges)} juge(s) = {len(tasks)} verdicts ; "
          f"{len(tasks) - len([t for t in tasks if (t[0]['unit_id'], t[1]) not in done])} déjà faits, "
          f"{len(todo)} à faire maintenant.")
    if args.dry_run or not todo:
        return

    lock = threading.Lock()
    t0, n_ok, n_err = time.time(), 0, 0

    def run(task: tuple[dict, str]) -> dict:
        u, judge_model = task
        rec = {k: u[k] for k in ("unit_id", "condition", "rfe", "version", "qid", "model",
                                 "variant", "expected_verdict")}
        rec.update(judge_model=judge_model, sans_source=not u["gold"].strip())
        try:
            rec["verdict"] = judge(u["question"], u["answer"], u["gold"], model=judge_model, as_dict=True)
            rec["verdict"].pop("question", None)
            rec["error"] = ""
        except Exception as e:  # noqa: BLE001
            rec["verdict"], rec["error"] = None, f"{type(e).__name__}: {e}"
        rec["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return rec

    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex, args.out.open("a", encoding="utf-8") as f:
        for i, rec in enumerate(ex.map(run, todo), 1):
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            if rec["error"]:
                n_err += 1
                print(f"  erreur {rec['unit_id']} [{rec['judge_model']}] : {rec['error'][:150]}")
            else:
                n_ok += 1
            if i % 10 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"{i}/{len(todo)} · {n_ok} ok, {n_err} erreurs · {el / 60:.1f} min "
                      f"· reste ~{el / i * (len(todo) - i) / 60:.0f} min", flush=True)
    print(f"Terminé. Verdicts dans {args.out}. Relancez pour reprendre les erreurs ; "
          f"--summary pour la synthèse.")


if __name__ == "__main__":
    main()
