"""Accès au routeur LLM compatible OpenAI (EuRouter, OpenRouter…).

  LLM_BASE_URL  point d'entrée du routeur (défaut : EuRouter ;
                OpenRouter : https://openrouter.ai/api/v1)
  LLM_API_KEY   clé d'API du routeur (obligatoire)
  JUDGE_MODEL   modèle juge par défaut
"""
from __future__ import annotations

import os

from openai import OpenAI

BASE_URL = os.environ.get("LLM_BASE_URL") or "https://api.eurouter.ai/api/v1"
DEFAULT_MODEL = os.environ.get("JUDGE_MODEL") or "qwen3-30b-a3b-instruct"


def api_key() -> str:
    key = os.environ.get("LLM_API_KEY")
    if not key:
        raise RuntimeError("LLM_API_KEY absente : définir la clé d'API du routeur LLM "
                           "(et LLM_BASE_URL si ce n'est pas EuRouter).")
    return key


def get_client() -> OpenAI:
    """Client OpenAI pointant sur le routeur LLM (variables d'environnement)."""
    return OpenAI(base_url=BASE_URL, api_key=api_key())


def list_models() -> list[str]:
    """Modèles proposés par le routeur ([] si indisponible)."""
    try:
        return sorted(m.id for m in get_client().models.list())
    except Exception:  # noqa: BLE001
        return []
