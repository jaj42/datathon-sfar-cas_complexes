"""Chemins des données, réglables par variables d'environnement.

  JUDGE_PROJECT_DIR  racine du dépôt (défaut : racine du dépôt git contenant ce paquet)
  JUDGE_DATASET_DIR  jeu de réponses (défaut : <projet>/answers/generated)
  JUDGE_SHARED_DIR   dossier partagé des verdicts et avis (défaut : demo_judge/partage)
  JUDGE_RECOS_DIR    recommandations extraites (défaut : <projet>/recos_json)
"""
from __future__ import annotations

import os
import pathlib

_HERE = pathlib.Path(__file__).resolve().parent              # .../demo_judge/src/demo_judge
LOCAL_DIR = _HERE.parents[1]                                  # .../demo_judge


def _env_path(name: str, default: pathlib.Path) -> pathlib.Path:
    value = os.environ.get(name)
    return pathlib.Path(value) if value else default


PROJECT = _env_path("JUDGE_PROJECT_DIR", LOCAL_DIR.parent)
DATASET_DIR = _env_path("JUDGE_DATASET_DIR", PROJECT / "answers" / "generated")
SHARED_DIR = _env_path("JUDGE_SHARED_DIR", LOCAL_DIR / "partage")
QUESTIONS_DIR = PROJECT / "questions"
RECOS_DIR = _env_path("JUDGE_RECOS_DIR", PROJECT / "recos_json")
