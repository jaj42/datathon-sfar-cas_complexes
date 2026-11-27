# /// script
# requires-python = ">=3.10"
# dependencies = ["httpx", "mcp"]
# ///
"""Run 2 : mêmes modèles, meilleur prompt + accès au RAG SFAR (serveur MCP).

- Modèles avec tool calling : boucle agentique, les outils MCP sont exposés comme
  fonctions OpenAI (mode "tools").
- Modèles sans tool calling (mistral-7b-instruct) : on appelle nous-mêmes
  `rechercher_recommandations` avec la question et on injecte les extraits (mode "rag_injecte").

Usage : LLM_API_KEY=... uv run answers/run_models_rag.py [--models m1,m2] [--limit N]
Sortie : answers/generated/llm_answers_rag.jsonl (reprise automatique).
"""
import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_models import (API_KEY, API_URL, EXTRA_PARAMS, MODELS, NO_SYSTEM_ROLE,  # noqa: E402
                        parse_questions, require_api_key)

OUT = Path(__file__).resolve().parent / "generated" / "llm_answers_rag.jsonl"
MCP_URL = "https://sfar-rag.fly.dev/mcp"
NO_TOOLS = {"mistral-7b-instruct", "qwen3-30b-a3b-instruct"}  # pas de tool calling sur EuRouter
MAX_TURNS = 8
MAX_TOOL_CHARS = 8000
MAX_TOKENS = 3000  # 1500 au départ ; relevé car ~6 % des réponses étaient tronquées

BASE_PROMPT = (
    "Tu es un assistant d'anesthésie français. Tu dois citer les recommandations de la SFAR "
    "pour tes réponses (titre, année, numéro de recommandation, grade). Réponds en français, "
    "de façon concise et directement utilisable par un anesthésiste-réanimateur."
)
TOOLS_PROMPT = (
    "\n\nTu as accès à des outils de recherche dans le corpus des recommandations SFAR. "
    "Utilise-les avant de répondre, et appuie ta réponse sur les passages retrouvés.\n\n"
    "Mode d'emploi du serveur de recherche :\n{instructions}"
)
INJECT_PROMPT = (
    "\n\nVoici des extraits des recommandations SFAR retrouvés pour cette question. "
    "Appuie ta réponse sur ces extraits.\n\n{extraits}"
)


def mcp_to_openai(tools):
    return [{"type": "function", "function": {
        "name": t.name, "description": (t.description or "")[:1500],
        "parameters": t.input_schema}} for t in tools]


def tool_text(result):
    parts = [c.text for c in result.content if getattr(c, "type", "") == "text"]
    txt = "\n".join(parts) or json.dumps(getattr(result, "structured_content", None), ensure_ascii=False)
    return txt[:MAX_TOOL_CHARS]


async def chat(client, payload):
    for attempt in range(8):
        r = await client.post(API_URL, json=payload)
        if r.status_code == 429 or r.status_code >= 500:
            await asyncio.sleep(min(60, 5 * (attempt + 1)))
            continue
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        return r.json()
    raise RuntimeError("trop de 429/5xx")


def add_usage(acc, u):
    for k in ("prompt_tokens", "completion_tokens", "cost"):
        acc[k] = acc.get(k, 0) + ((u or {}).get(k) or 0)


async def answer_with_tools(client, session, tools, instructions, model, question):
    msgs = [{"role": "system", "content": BASE_PROMPT + TOOLS_PROMPT.format(instructions=instructions)},
            {"role": "user", "content": question}]
    usage, calls = {}, []
    for turn in range(MAX_TURNS):
        last = turn == MAX_TURNS - 1
        payload = {"model": model, "temperature": 0.3, "max_tokens": MAX_TOKENS, "messages": msgs,
                   **EXTRA_PARAMS.get(model, {})}
        if not last:
            payload["tools"] = tools
        else:  # dernier tour : on force une réponse finale
            msgs.append({"role": "user", "content": "Rédige maintenant ta réponse finale, sans appeler d'outil."})
        d = await chat(client, payload)
        add_usage(usage, d.get("usage"))
        ch = d["choices"][0]
        msg = ch["message"]
        tcs = msg.get("tool_calls") or []
        if not tcs:
            return (msg.get("content") or "").strip(), ch.get("finish_reason"), calls, usage, turn + 1
        msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tcs})
        for tc in tcs:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
                res = tool_text(await session.call_tool(name, args))
            except Exception as e:  # argument invalide, outil inconnu… : on le dit au modèle
                args, res = tc["function"].get("arguments"), f"Erreur outil : {e}"
            calls.append({"name": name, "args": args, "result_chars": len(res)})
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": res})
    return "", "max_turns", calls, usage, MAX_TURNS


async def answer_injected(client, session, model, question):
    args = {"question": question, "nb_resultats": 8}
    extraits = tool_text(await session.call_tool("rechercher_recommandations", args))
    sys_prompt = BASE_PROMPT + INJECT_PROMPT.format(extraits=extraits)
    if model in NO_SYSTEM_ROLE:
        msgs = [{"role": "user", "content": f"{sys_prompt}\n\nQuestion : {question}"}]
    else:
        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": question}]
    d = await chat(client, {"model": model, "temperature": 0.3, "max_tokens": MAX_TOKENS, "messages": msgs,
                            **EXTRA_PARAMS.get(model, {})})
    usage = {}
    add_usage(usage, d.get("usage"))
    ch = d["choices"][0]
    calls = [{"name": "rechercher_recommandations", "args": args, "result_chars": len(extraits)}]
    return (ch["message"].get("content") or "").strip(), ch.get("finish_reason"), calls, usage, 1


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    require_api_key()

    records = parse_questions()[: args.limit] if args.limit else parse_questions()
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            if d.get("answer"):
                done.add((d["model"], d["rfe"], d["version"], d["qid"]))
    jobs = [(m, r) for m in args.models.split(",") for r in records
            if (m, r["rfe"], r["version"], r["qid"]) not in done]
    print(f"{len(jobs)} réponses à produire ({len(done)} déjà faites)", flush=True)

    sem = asyncio.Semaphore(args.workers)
    async with streamable_http_client(MCP_URL) as (rs, ws), ClientSession(rs, ws) as session:
        init = await session.initialize()
        instructions = init.instructions or ""
        tools = mcp_to_openai((await session.list_tools()).tools)
        async with httpx.AsyncClient(headers={"Authorization": f"Bearer {API_KEY}"}, timeout=240) as client:
            fout = open(OUT, "a", encoding="utf-8")
            n = 0

            async def run(m, r):
                nonlocal n
                async with sem:
                    t0 = time.time()
                    try:
                        if m in NO_TOOLS:
                            res = await answer_injected(client, session, m, r["question"])
                            mode = "rag_injecte"
                        else:
                            res = await answer_with_tools(client, session, tools, instructions, m, r["question"])
                            mode = "tools"
                    except Exception as e:
                        print(f"ERREUR {m} {r['rfe']} {r['version']} Q{r['qid']}: {e}", flush=True)
                        return
                    answer, finish, calls, usage, turns = res
                    row = {"rfe": r["rfe"], "version": r["version"], "qid": r["qid"], "model": m,
                           "condition": "rag_sfar", "mode": mode, "question": r["question"],
                           "answer": answer, "finish_reason": finish, "tool_calls": calls,
                           "n_turns": turns, "usage": usage, "latency_s": round(time.time() - t0, 2),
                           "timestamp": datetime.now(timezone.utc).isoformat()}
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fout.flush()
                    n += 1
                    if n % 25 == 0:
                        print(f"{n}/{len(jobs)}", flush=True)

            await asyncio.gather(*(run(m, r) for m, r in jobs))
            fout.close()
    print("terminé", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
