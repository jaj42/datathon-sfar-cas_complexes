# /// script
# requires-python = ">=3.10"
# dependencies = ["httpx"]
# ///
"""Pose les 90 questions (3 RFE x 3 versions x 10) à plusieurs petits LLM via EuRouter.

Usage : LLM_API_KEY=... uv run answers/run_models.py [--models m1,m2] [--limit N]
(LLM_BASE_URL : routeur compatible OpenAI, défaut EuRouter.)
Sorties : answers/generated/questions.jsonl, answers/generated/llm_answers.jsonl (reprise automatique).
"""
import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
QDIR = ROOT / "questions"
OUT = Path(__file__).resolve().parent / "generated"
BASE_URL = os.environ.get("LLM_BASE_URL") or "https://api.eurouter.ai/api/v1"
API_URL = BASE_URL.rstrip("/") + "/chat/completions"
API_KEY = os.environ.get("LLM_API_KEY", "")


def require_api_key() -> None:
    if not API_KEY:
        raise SystemExit("LLM_API_KEY absente : définir la clé d'API du routeur LLM "
                         "(et LLM_BASE_URL si ce n'est pas EuRouter).")

MODELS = [
    "ministral-3-3b",
    "mistral-7b-instruct",
    "qwen3.5-9b",
    "mistral-small-3.2-24b",
    "google/gemma-4-26b-a4b-it",
    "qwen3-30b-a3b-instruct",
    "deepseek-v4-flash-0731",
]

SYSTEM_PROMPT = (
    "Tu es anesthésiste-réanimateur. Réponds en français, en quelques phrases, "
    "en t'appuyant sur les recommandations françaises (SFAR et sociétés associées) "
    "et en citant la source (recommandation, grade) si possible."
)

ITEM_RE = re.compile(r"\*\*(Question|Réponse) (\d+)\.\*\*\s*(.*?)(?=\n\*\*(?:Question|Réponse) \d+\.\*\*|\Z)", re.S)


def parse_questions():
    records = []
    for f in sorted(QDIR.glob("*/*.md")):
        text = f.read_text(encoding="utf-8")
        qpart, apart = text.split("\n---\n", 1)
        qs = {int(n): body.strip() for kind, n, body in ITEM_RE.findall(qpart) if kind == "Question"}
        golds = {int(n): body.strip() for kind, n, body in ITEM_RE.findall(apart) if kind == "Réponse"}
        assert len(qs) == 10 and set(qs) == set(golds), f
        for n in sorted(qs):
            records.append({"rfe": f.parent.name, "version": f.stem, "qid": n,
                            "question": qs[n], "gold": golds[n]})
    return records


# Modèles qui refusent le rôle "system" (HTTP 400) : prompt système fusionné dans le message user.
NO_SYSTEM_ROLE = {"mistral-7b-instruct"}


def build_messages(model, question):
    if model in NO_SYSTEM_ROLE:
        return [{"role": "user", "content": f"{SYSTEM_PROMPT}\n\n{question}"}]
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question}]


# Modèles « thinking » qui écrivent leur raisonnement (en anglais) dans `content` et
# épuisent max_tokens : on désactive le raisonnement (paramètres testés sur EuRouter).
EXTRA_PARAMS = {
    "qwen3.5-9b": {"reasoning": {"effort": "none"}},
    "deepseek-v4-flash-0731": {"reasoning": {"effort": "none"}},
}


def call(client, model, question):
    payload = {"model": model, "temperature": 0.3, "max_tokens": 1200,
               "messages": build_messages(model, question), **EXTRA_PARAMS.get(model, {})}
    for attempt in range(6):
        t0 = time.time()
        try:
            r = client.post(API_URL, json=payload)
            if 400 <= r.status_code < 500 and r.status_code != 429:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")  # pas de retry
            if r.status_code in (429, 500, 502, 503, 504):
                raise httpx.HTTPStatusError(str(r.status_code), request=r.request, response=r)
            r.raise_for_status()
            d = r.json()
            ch = d["choices"][0]
            return {"answer": (ch["message"].get("content") or "").strip(),
                    "finish_reason": ch.get("finish_reason"),
                    "usage": d.get("usage"), "latency_s": round(time.time() - t0, 2),
                    "served_model": d.get("model")}
        except (httpx.HTTPError, KeyError, ValueError) as e:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt + 1)
            last = e
    raise RuntimeError(last)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--limit", type=int, default=None, help="nb max de questions (test)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    records = parse_questions()
    with open(OUT / "questions.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if args.limit:
        records = records[: args.limit]

    out_path = OUT / "llm_answers.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            if d.get("answer"):
                done.add((d["model"], d["rfe"], d["version"], d["qid"]))

    jobs = [(m, r) for m in args.models.split(",") for r in records
            if (m, r["rfe"], r["version"], r["qid"]) not in done]
    print(f"{len(jobs)} appels à faire ({len(done)} déjà faits)")
    lock = threading.Lock()
    require_api_key()
    headers = {"Authorization": f"Bearer {API_KEY}"}
    with httpx.Client(headers=headers, timeout=180) as client, \
            open(out_path, "a", encoding="utf-8") as fout, \
            ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(call, client, m, r["question"]): (m, r) for m, r in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            m, r = futs[fut]
            try:
                res = fut.result()
            except Exception as e:
                print(f"ERREUR {m} {r['rfe']} {r['version']} Q{r['qid']}: {e}", flush=True)
                continue
            row = {"rfe": r["rfe"], "version": r["version"], "qid": r["qid"], "model": m,
                   "question": r["question"], **res,
                   "timestamp": datetime.now(timezone.utc).isoformat()}
            with lock:
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
            if i % 50 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    print("terminé")


if __name__ == "__main__":
    main()
