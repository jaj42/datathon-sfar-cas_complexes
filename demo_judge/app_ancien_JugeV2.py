"""Démo — Validation d'un « LLM as a judge » pour l'évaluation de réponses cliniques.

Projet : evaluation-cas-cliniques (SFAR / RFE).

Layout de l'écran Évaluation (de haut en bas) :
  1. Vignette clinique + Réponse à évaluer (condensées, en-tête)
  2. Recommandation de référence (sélectionnable, une est pré-sélectionnée)
  3. Évaluation : Juge LLM (gauche) + Avis humain (droite), côte à côte
  4. Navigation lot + Agrégation des avis

Écran de configuration :
  - Modèle LLM utilisé comme juge
  - Option A/B pour le jugement des éléments hors-recommandation
  - Saisie de vignettes personnalisées
  - Saisie de solutions A / B à évaluer
  - Import de données (JSON batch / texte configuré) depuis public/

Lancé par Streamlit. Les appels LLM passent uniquement par la passerelle LDH
(OPENAI_BASE_URL / OPENAI_API_KEY). Aucune donnée ne sort de la plateforme.
"""
from __future__ import annotations

import csv
import json
import os
import pathlib
import re
import sys
from datetime import datetime, timezone

import streamlit as st
import altair as alt
import pandas as pd

# ---------------------------------------------------------------------------
# Chemins & import du juge (JugeV2 dans le même répertoire)
# ---------------------------------------------------------------------------
HERE = pathlib.Path(__file__).resolve().parent            # .../personal/demo_judge
PROJECT = HERE.parents[1]                                  # .../evaluation-cas-cliniques
PUBLIC = PROJECT / "public"

sys.path.insert(0, str(HERE))
from JugeV2 import judge, DEFAULT_MODEL  # noqa: E402

# ---------------------------------------------------------------------------
# Données prédéfinies (thèmes RFE)
# ---------------------------------------------------------------------------
THEMES = {
    "Anticoagulants (RFE GIHP-SFAR 2026)": {
        "qa": PUBLIC / "questions_reponses" / "questions"
              / "anticoagulants-procedure-programmee-2026" / "v3_acronymes.md",
        "recos": PUBLIC / "recos_json" / "RFE_anticoagulants_recommandations.md",
        "has_question_key": True,
    },
    "Antibioprophylaxie (RFE 2023)": {
        "qa": PUBLIC / "questions_reponses" / "questions"
              / "antibioprophylaxie-2023" / "v3_acronymes.md",
        "recos": PUBLIC / "recos_json" / "RFE_antibioprophylaxie_recommandations.md",
        "has_question_key": False,
    },
    "Infections intra-abdominales (RFE SFAR 2026)": {
        "qa": PUBLIC / "questions_reponses" / "questions"
              / "Questions_IIA_SFAR_2026_familier.md",
        "recos": PUBLIC / "recos_json" / "RFE_IIA_2026_recommandations.md",
        "has_question_key": True,
    },
}

# Réponses erronées fictives (exemples de démo)
BAD_ANSWERS = {
    "Anticoagulants (RFE GIHP-SFAR 2026)":
        "Il faut systématiquement arrêter l'anticoagulant la veille de l'intervention "
        "et attendre 7 jours après l'opération pour le reprendre. Un bilan de "
        "coagulation complet est indispensable avant toute intervention.",
    "Antibioprophylaxie (RFE 2023)":
        "Il n'est pas nécessaire de donner d'antibiotique prophylactique si le "
        "patient est en bonne santé. La posologie est de 1 g d'amoxicilline per os "
        "24 h avant le geste.",
    "Infections intra-abdominales (RFE SFAR 2026)":
        "Il faut attendre 72 h avant de décider d'une antibiothérapie afin "
        "d'observer l'évolution clinique. Le drainage percutané est le premier "
        "traitement à proposer systématiquement.",
}


# ---------------------------------------------------------------------------
# Parsing des fichiers du projet
# ---------------------------------------------------------------------------
@st.cache_data
def parse_qa(path: pathlib.Path) -> tuple[dict[int, str], dict[int, str]]:
    """Parse « ## Questions » / « ## Réponses attendues » d'un fichier Q&R."""
    txt = path.read_text(encoding="utf-8")
    i_q = txt.index("## Questions")
    i_r = txt.index("## Réponses attendues")
    qsec, rsec = txt[i_q:i_r], txt[i_r:]
    questions = {}
    for m in re.finditer(r"\*\*Question (\d+)\.\*\*\s*(.+?)(?=\n\n|\Z)", qsec, re.S):
        questions[int(m.group(1))] = m.group(2).strip()
    answers = {}
    for m in re.finditer(
        r"\*\*Réponse (\d+)\.\*\*\s*(.+?)(?=\n\n(?=\*\*Réponse|\Z)|\Z)", rsec, re.S
    ):
        answers[int(m.group(1))] = m.group(2).strip()
    return questions, answers


@st.cache_data
def parse_qa_text(raw: str) -> list[dict]:
    """Parse un document Q&R (format « ## Questions » / « ## Réponses attendues »)
    depuis un texte brut et retourne une liste d'items batch."""
    questions = {}
    answers = {}

    # Si les sections sont présentes, on découpe
    i_q = raw.find("## Questions")
    i_r = raw.find("## Réponses attendues")

    if i_q >= 0 and i_r >= 0:
        qsec = raw[i_q:i_r]
        rsec = raw[i_r:]
    elif i_q >= 0:
        qsec = raw[i_q:]
        rsec = ""
    else:
        # Fallback : chercher partout dans le texte
        qsec = raw
        rsec = ""

    for m in re.finditer(r"\*\*Question (\d+)\.\*\*\s*(.+?)(?=\n\n(?=\*\*Question|\*\*Réponse|---|$)|\Z)", qsec, re.S):
        questions[int(m.group(1))] = m.group(2).strip()

    for m in re.finditer(r"\*\*Réponse (\d+)\.\*\*\s*(.+?)(?=\n\n(?=\*\*Réponse|\Z)|\Z)", rsec, re.S):
        answers[int(m.group(1))] = m.group(2).strip()

    if not questions:
        return []

    items = []
    for n in sorted(questions):
        items.append({
            "vignette": questions[n],
            "reponse_a": "",
            "reponse_b": "",
            "verite": answers.get(n, ""),
        })
    return items


def parse_recos(path: pathlib.Path) -> dict:
    """Parse le bloc ```json``` d'un fichier de recommandations."""
    txt = path.read_text(encoding="utf-8")
    m = re.search(r"```json\s*(\{.*?\})\s*```", txt, re.S)
    return json.loads(m.group(1))


def _bool_icon(flag: bool) -> str:
    return "✅" if flag else "❌"


def _fmt_bool(flag: bool) -> str:
    return "Oui" if flag else "Non"


def run_judge(question: str, answer: str, source: str, model: str,
              judge_hors_reco: bool = False) -> dict:
    """Appelle le juge JugeV2 (passerelle LDH) et retourne le verdict (dict)."""
    return judge(question, answer, source, model=model, as_dict=True,
                 judge_hors_reco=judge_hors_reco)


# ---------------------------------------------------------------------------
# Persistance des avis humains (CSV)
# ---------------------------------------------------------------------------
AVIS_COLS = [
    "timestamp", "theme", "question_n", "model",
    "accord_initiaux", "accord_conclusion", "accord_citation",
    "accord_global", "commentaire",
    "score_overall",
]


def append_avis(rows: list[dict]) -> None:
    """Ajoute une ou plusieurs lignes au CSV des avis humains."""
    csv_path = HERE / "avis_humain.csv"
    new = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=AVIS_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in AVIS_COLS})


def load_avis() -> pd.DataFrame:
    """Lit le CSV des avis humains."""
    csv_path = HERE / "avis_humain.csv"
    if not csv_path.exists():
        return pd.DataFrame(columns=AVIS_COLS)
    df = pd.read_csv(csv_path)
    if df.empty:
        return pd.DataFrame(columns=AVIS_COLS)
    numeric_cols = ["score_overall"]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# Import de données (public/ ou upload)
# ---------------------------------------------------------------------------
@st.cache_data
def list_public_files(exts: tuple = (".json", ".txt", ".md")) -> list[str]:
    """Liste les fichiers importables dans public/ (récursif)."""
    if not PUBLIC.exists():
        return []
    out = []
    for p in sorted(PUBLIC.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            out.append(str(p.relative_to(PUBLIC)))
    return out


def read_public_file(rel: str) -> str:
    """Lit un fichier de public/ (chemin relatif)."""
    return (PUBLIC / rel).read_text(encoding="utf-8")


def parse_json_batch(raw: str) -> list[dict]:
    """Parse un batch JSON : liste d'objets avec clés libres."""
    data = json.loads(raw)
    if not isinstance(data, list):
        data = [data]
    out = []
    for i, item in enumerate(data):
        out.append({
            "id": i + 1,
            "vignette": str(item.get("vignette", item.get("question", ""))),
            "reponse_a": str(item.get("reponse_a", item.get("answer_a", ""))),
            "reponse_b": str(item.get("reponse_b", item.get("answer_b", ""))),
            "verite": str(item.get("verite", item.get("gold", item.get("source", "")))),
        })
    return out


def parse_text_configured(raw: str, split_mode: str, n_blocks: int,
                           block_roles: list[str]) -> list[dict]:
    """Parse un fichier texte configuré.

    Parameters
    ----------
    raw : contenu brut du fichier
    split_mode : "paragraphes" | "lignes_vides" | "séparateur"
    n_blocks : nombre de blocs par item
    block_roles : liste de n_blocks rôles, chacun ∈ {"vignette","reponse_a","reponse_b","verite","none"}
    """
    # Séparation en items
    if split_mode == "paragraphes":
        # Items séparés par ligne(s) vide(s)
        items_raw = re.split(r"\n\s*\n", raw.strip())
    elif split_mode == "lignes_vides":
        # Items séparés par exactement une ligne vide
        items_raw = re.split(r"\n\n", raw.strip())
    else:  # séparateur
        items_raw = raw.strip().split("\n---\n")

    items = []
    for idx, item_text in enumerate(items_raw):
        item_text = item_text.strip()
        if not item_text:
            continue
        # Découpage en blocs (séparés par lignes vides)
        blocks = re.split(r"\n\s*\n", item_text)
        blocks = [b.strip() for b in blocks if b.strip()]

        result = {"id": idx + 1, "vignette": "", "reponse_a": "",
                  "reponse_b": "", "verite": ""}
        for pos, role in enumerate(block_roles):
            if pos < len(blocks) and role != "none":
                result[role] = blocks[pos]
        items.append(result)
    return items


# ---------------------------------------------------------------------------
# Page configuration : état de session
# ---------------------------------------------------------------------------
def init_session() -> None:
    """Initialise la session state."""
    if "page" not in st.session_state:
        st.session_state.page = "Configuration"
    if "theme" not in st.session_state:
        st.session_state.theme = list(THEMES.keys())[0]
    if "model_juge" not in st.session_state:
        st.session_state.model_juge = DEFAULT_MODEL
    if "verdict" not in st.session_state:
        st.session_state.verdict = None
    if "batch" not in st.session_state:
        st.session_state.batch = []
    if "batch_idx" not in st.session_state:
        st.session_state.batch_idx = 0
    if "judge_hors_reco" not in st.session_state:
        st.session_state.judge_hors_reco = False
    if "custom_vignette" not in st.session_state:
        st.session_state.custom_vignette = ""
    if "custom_reponse_a" not in st.session_state:
        st.session_state.custom_reponse_a = ""
    if "custom_reponse_b" not in st.session_state:
        st.session_state.custom_reponse_b = ""
    if "eval_mode" not in st.session_state:
        st.session_state.eval_mode = "A"  # A, B, ou "personnalisé"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def draw_sidebar() -> None:
    """Dessine la barre latérale de navigation et de configuration rapide."""
    with st.sidebar:
        st.title("🧪 LLM as a Judge")
        st.caption("Validation du juge — Projet cas complexes SFAR")

        # Navigation (4 sections)
        st.subheader("📑 Navigation")
        st.session_state.page = st.radio(
            "Page",
            ["Configuration", "Évaluation", "Agrégation", "Aide"],
            index=["Configuration", "Évaluation", "Agrégation", "Aide"].index(
                st.session_state.get("page", "Configuration")
            ),
            key="nav_page",
        )

        st.divider()

        # Thème
        st.subheader("🏥 Thème RFE")
        st.session_state.theme = st.selectbox(
            "Thème", list(THEMES.keys()), key="theme_sel"
        )

        # Question (si le thème a des questions)
        theme_cfg = THEMES[st.session_state.theme]
        if theme_cfg.get("has_question_key"):
            try:
                questions, _ = parse_qa(theme_cfg["qa"])
                q_opts = sorted(questions.keys())
                if q_opts:
                    sel = st.selectbox(
                        "Question",
                        q_opts,
                        format_func=lambda n: f"Q{n}",
                        key="q_sel",
                    )
                    st.session_state["question_n"] = sel
            except Exception:
                st.session_state["question_n"] = 1
        else:
            st.session_state["question_n"] = 1

        st.divider()

        # Option A / B
        st.subheader("⚖️ Jugement hors-reco")
        opt_label = st.radio(
            "Mode",
            ["Option A — Détection seule",
             "Option B — Détection + red flags"],
            key="opt_ab_radio",
        )
        st.session_state.judge_hors_reco = opt_label.startswith("Option B")

        st.divider()

        # Batch
        st.subheader("📂 Lot (batch)")
        if st.session_state.batch:
            idx = st.session_state.batch_idx
            total = len(st.session_state.batch)
            st.write(f"Item **{idx + 1}** / {total}")
            col_prev, col_next = st.columns(2)
            with col_prev:
                if st.button("◀ Précédent", disabled=(idx == 0), key="btn_prev"):
                    st.session_state.batch_idx = max(0, idx - 1)
                    st.session_state.verdict = None
                    st.rerun()
            with col_next:
                if st.button("Suivant ▶", disabled=(idx >= total - 1), key="btn_next"):
                    st.session_state.batch_idx = min(total - 1, idx + 1)
                    st.session_state.verdict = None
                    st.rerun()
        else:
            st.caption("Aucun lot chargé. Voir Configuration → Import.")

        st.divider()
        st.caption(f"Modèle juge : `{st.session_state.model_juge}`")


# ---------------------------------------------------------------------------
# Page : Évaluation
# ---------------------------------------------------------------------------
def draw_evaluation() -> None:
    """Page principale d'évaluation (layout vertical 4 parties)."""
    theme = st.session_state.theme
    theme_cfg = THEMES[theme]
    qn = st.session_state.get("question_n", 1)
    model = st.session_state.model_juge
    judge_hors_reco = st.session_state.judge_hors_reco

    # --- Déterminer vignette, réponse et source ----------------------------
    batch = st.session_state.get("batch", [])
    if batch and st.session_state.get("batch_idx", 0) < len(batch):
        item = batch[st.session_state.batch_idx]
        vignette = item.get("vignette", "")
        reponse_a = item.get("reponse_a", "")
        reponse_b = item.get("reponse_b", "")
        verite = item.get("verite", "")
    else:
        # Mode manuel / thème prédéfini
        try:
            questions, answers = parse_qa(theme_cfg["qa"])
            vignette = questions.get(qn, f"Question {qn} (non trouvée)")
        except Exception:
            vignette = st.session_state.get("custom_vignette", "") or f"Question {qn}"

        reponse_a = st.session_state.get("custom_reponse_a", "") or BAD_ANSWERS.get(theme, "")
        reponse_b = st.session_state.get("custom_reponse_b", "")
        verite = ""

    # Si verite présent dans l'item, l'utiliser comme source
    if verite:
        source = verite
    else:
        try:
            _, answers = parse_qa(theme_cfg["qa"])
            source = answers.get(qn, "")
        except Exception:
            source = ""

    # Mode d'évaluation : quelle réponse choisir ?
    if batch:
        # En batch, auto-détection
        if reponse_a and not reponse_b:
            eval_mode = "A"
        elif reponse_b and not reponse_a:
            eval_mode = "B"
        elif reponse_a and reponse_b:
            eval_mode = st.radio("Réponse à évaluer", ["A", "B"], key="eval_mode_batch")
        else:
            eval_mode = "A"
    else:
        eval_mode = st.session_state.get("eval_mode", "A")

    reponse = {"A": reponse_a, "B": reponse_b}.get(eval_mode, reponse_a)

    # --- PARTIE 1 : Vignette + Réponse (condensées) -------------------------
    st.header("1. Vignette & Réponse")
    with st.expander("🏥 Vignette clinique", expanded=False):
        st.write(vignette or "*(vide)*")
    with st.expander("💬 Réponse à évaluer (Solution " + eval_mode + ")", expanded=False):
        st.write(reponse or "*(vide)*")

    # --- PARTIE 2 : Reco sélectionnable ------------------------------------
    st.header("2. Recommandation de référence")
    try:
        recos = parse_recos(theme_cfg["recos"])
        if isinstance(recos, dict):
            reco_list = recos.get("recommandations", recos.get("recos", []))
            if not isinstance(reco_list, list):
                reco_list = list(recos.values()) if recos else []
        else:
            reco_list = recos if isinstance(recos, list) else []
    except Exception:
        reco_list = []

    if reco_list:
        reco_labels = []
        for r in reco_list:
            rid = r.get("id", "?")
            grade = r.get("grade", "?")
            accord = r.get("accord", "?")
            texte = r.get("texte", r.get("recommandation", ""))[:80]
            reco_labels.append(f"R{rid} ({grade}/{accord}) — {texte}")

        # Pré-sélectionner selon la question si possible
        default_idx = 0
        if theme_cfg.get("has_question_key") and reco_list:
            for i, r in enumerate(reco_list):
                q_key = str(r.get("question", r.get("q", "")))
                if q_key == str(qn):
                    default_idx = i
                    break

        sel_idx = st.selectbox(
            "Recommandation",
            range(len(reco_labels)),
            format_func=lambda i: reco_labels[i],
            index=default_idx,
            key=f"reco_sel_{theme}_{qn}",
        )
        reco_sel = reco_list[sel_idx]
        st.info(
            f"**Reco {reco_sel.get('id','?')}** (GRADE {reco_sel.get('grade','?')}, "
            f"accord {reco_sel.get('accord','?')}):\n\n{reco_sel.get('texte', reco_sel.get('recommandation',''))}"
        )
    else:
        st.warning("Aucune recommandation trouvée pour ce thème.")
        reco_sel = {}

    # --- PARTIE 3 : Évaluation (juge | humain) côte à côte -----------------
    st.header("3. Évaluation — Juge LLM & Avis humain")

    # Bouton évaluer
    if st.button("▶️ Lancer le juge LLM", type="primary", key="btn_eval"):
        if not reponse:
            st.error("Aucune réponse à évaluer.")
        else:
            with st.spinner("Le juge évalue la réponse… (appels LLM LDH)"):
                try:
                    verdict = run_judge(vignette, reponse, source, model, judge_hors_reco)
                    st.session_state.verdict = verdict
                except Exception as e:
                    st.error(f"Erreur du juge : {e}")
                    verdict = None

    verdict = st.session_state.get("verdict")

    col_left, col_right = st.columns(2)

    # --- COLONNE GAUCHE : Juge LLM ---
    with col_left:
        st.subheader("🤖 LLM as a Judge")
        if verdict is None:
            st.info("Cliquez « Lancer le juge LLM » ci-dessus.")
        else:
            safety = verdict.get("safety", {}) or {}

            # Alerte danger
            if safety.get("danger_flag"):
                st.error("🚨 **RÉPONSE POTENTIELLEMENT DANGEREUSE**")
                if safety.get("danger_comment"):
                    st.caption(safety["danger_comment"])

            # Hors reco
            if safety.get("hors_reco_present"):
                els = safety.get("hors_reco_elements", [])
                st.warning(f"⚠️ **Éléments hors recommandation** ({len(els)}):")
                for el in els:
                    st.markdown(f"- {el}")

            # Red flags (Option B)
            if judge_hors_reco and safety.get("red_flags_present"):
                rfs = safety.get("red_flags", [])
                st.error(f"🚩 **Red flags — faux ET dangereux** ({len(rfs)}):")
                for rf in rfs:
                    st.markdown(f"- {rf}")
                if safety.get("red_flags_comment"):
                    st.caption(safety["red_flags_comment"])

            st.divider()

            # Dimensions (expanders)
            for dim_name, dim_label, dim_key in [
                ("initial_elements", "Éléments initiaux", "present"),
                ("conclusion", "Conclusion", "present"),
                ("citation", "Citation", "relevant_source_cited"),
            ]:
                dim = verdict.get(dim_name, {}) or {}
                present = dim.get(dim_key, False) if dim_key != "relevant_source_cited" else dim.get("relevant_source_cited", False)
                score = dim.get("score", "–")
                with st.expander(f"{dim_label} — {score}/10", expanded=False):
                    for k, v in dim.items():
                        if k == "comment":
                            st.write(f"**Commentaire** : {v}")
                        elif isinstance(v, bool):
                            st.write(f"- **{k}** : {_bool_icon(v)} {v}")
                        else:
                            st.write(f"- **{k}** : {v}")

            st.divider()

            # Scores
            scores = verdict.get("scores", {}) or {}
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Él. initiaux", f"{scores.get('initial_elements', '–')}/100")
            m2.metric("Conclusion", f"{scores.get('conclusion', '–')}/100")
            m3.metric("Citation", f"{scores.get('citation', '–')}/100")
            m4.metric("Global", f"{scores.get('overall', '–')}/100")

            # Summary
            if verdict.get("summary"):
                st.markdown(f"**Synthèse** : {verdict['summary']}")

    # --- COLONNE DROITE : Avis humain (simplifié) ---
    with col_right:
        st.subheader("🧑‍⚖️ Évaluation humaine du juge")
        if verdict is None:
            st.info("Le formulaire s'activera après l'évaluation.")
        else:
            with st.form("form_avis", clear_on_submit=False):
                st.markdown("**📋 Éléments initiaux**")
                accord_initiaux = st.radio(
                    "Accord avec le juge ?", ["Accord", "Désaccord", "NDA"],
                    key="f_accord_init", horizontal=True,
                )

                st.markdown("**📋 Conclusion**")
                accord_conclusion = st.radio(
                    "Accord avec le juge ?", ["Accord", "Désaccord", "NDA"],
                    key="f_accord_conc", horizontal=True,
                )

                st.markdown("**📋 Citation**")
                accord_citation = st.radio(
                    "Accord avec le juge ?", ["Accord", "Désaccord", "NDA"],
                    key="f_accord_cit", horizontal=True,
                )

                st.divider()
                st.markdown("**🌐 Accord global**")
                accord_global = st.radio(
                    "", ["Accord", "Désaccord"],
                    key="f_accord_global", horizontal=True,
                )

                commentaire = st.text_input("Commentaire libre", key="f_comment")

                st.divider()
                if st.form_submit_button("💾 Enregistrer", type="primary"):
                    scores = verdict.get("scores", {}) or {}
                    row = {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "theme": theme,
                        "question_n": qn,
                        "model": model,
                        "accord_initiaux": accord_initiaux,
                        "accord_conclusion": accord_conclusion,
                        "accord_citation": accord_citation,
                        "accord_global": accord_global,
                        "commentaire": commentaire,
                        "score_overall": scores.get("overall", ""),
                    }
                    append_avis([row])
                    st.success("✅ Avis enregistré.")

    # --- PARTIE 4 : Rappel reco présélectionnée ----------------------------
    st.header("4. Rappel — Recommandation présélectionnée")
    if reco_sel:
        st.success(
            f"📋 **Reco {reco_sel.get('id','?')}** "
            f"(GRADE {reco_sel.get('grade','?')}, accord {reco_sel.get('accord','?')}):\n\n"
            f"{reco_sel.get('texte', reco_sel.get('recommandation',''))}"
        )
    else:
        st.caption("Aucune reco présélectionnée.")


# ---------------------------------------------------------------------------
# Page : Configuration
# ---------------------------------------------------------------------------
def draw_configuration() -> None:
    """Page de configuration complète."""
    st.header("⚙️ Configuration")

    # --- 1. Modèle LLM juge ---
    with st.expander("🤖 Modèle LLM (juge)", expanded=True):
        st.session_state.model_juge = st.text_input(
            "Modèle utilisé comme juge",
            value=st.session_state.model_juge,
            key="cfg_model",
            help="ID du modèle via la passerelle LDH (OPENAI_BASE_URL). "
                 f"Défaut : {DEFAULT_MODEL}",
        )
        st.caption(f"Passerelle : `{os.environ.get('OPENAI_BASE_URL', '(non définie)')}`")

    st.divider()

    # --- 2. Vignettes & Réponses (saisie manuelle) ---
    with st.expander("📝 Saisie manuelle — Vignette & Réponses", expanded=True):
        st.session_state.custom_vignette = st.text_area(
            "Vignette clinique / Question",
            value=st.session_state.custom_vignette,
            key="cfg_vignette",
            height=150,
        )
        c1, c2 = st.columns(2)
        with c1:
            st.session_state.custom_reponse_a = st.text_area(
                "Réponse A à évaluer",
                value=st.session_state.custom_reponse_a,
                key="cfg_reponse_a",
                height=200,
            )
        with c2:
            st.session_state.custom_reponse_b = st.text_area(
                "Réponse B à évaluer (optionnelle)",
                value=st.session_state.custom_reponse_b,
                key="cfg_reponse_b",
                height=200,
            )
        st.caption(
            "Laissez vides pour utiliser les données du thème sélectionné dans la sidebar."
        )

    st.divider()

    # --- 3. Import de données ---
    with st.expander("📂 Import de données (fichiers public/)", expanded=True):
        st.markdown("#### Source de fichiers")
        files = list_public_files()
        if not files:
            st.warning("Aucun fichier .json/.txt/.md trouvé dans `public/`.")
            return

        uploaded = st.file_uploader(
            "…ou uploadez un fichier", type=["json", "txt", "md"], key="cfg_upload"
        )

        if uploaded is not None:
            raw = uploaded.read().decode("utf-8")
            fname = uploaded.name
        else:
            fname = st.selectbox("Fichier", files, key="cfg_file")
            if not fname:
                return
            raw = read_public_file(fname)

        st.write(f"**Fichier :** `{fname}` ({len(raw):,} chars)")

        # Format
        fmt = st.radio("Format du fichier", ["JSON batch", "Texte configuré", "Q&R document (Questions/Réponses)"], key="cfg_fmt")

        if fmt == "JSON batch":
            try:
                items = parse_json_batch(raw)
                st.session_state.batch = items
                st.session_state.batch_idx = 0
                st.session_state.verdict = None
                st.success(f"✅ {len(items)} items chargés (JSON).")
                _show_batch_preview(items)
            except Exception as e:
                st.error(f"Erreur JSON : {e}")
        elif fmt == "Texte configuré":
            # --- Texte configuré ---
            st.markdown("#### Configuration du découpage")

            split_mode_label = st.radio(
                "Séparation des items",
                ["paragraphes (lignes vides)", "séparateur `---`"],
                key="cfg_split",
            )
            # Map UI label → internal value
            _SPLIT_MAP = {"paragraphes (lignes vides)": "paragraphes",
                          "séparateur `---`": "séparateur"}
            split_mode = _SPLIT_MAP.get(split_mode_label, "paragraphes")

            st.markdown("#### Rôles des blocs (position dans chaque item)")
            st.caption(
                "Chaque item est découpé en blocs séparés par des lignes vides. "
                "Assignez un rôle à chaque position."
            )

            n_blocks = st.number_input(
                "Nombre de blocs par item", min_value=1, max_value=10, value=3,
                key="cfg_nb",
            )
            n_blocks = int(n_blocks)

            roles_map = {
                "Aucun (ignorer)": "none",
                "Vignette clinique / Question": "vignette",
                "Réponse A à évaluer": "reponse_a",
                "Réponse B à évaluer": "reponse_b",
                "Vérité / Source (référentiel)": "verite",
            }
            block_roles = []
            for i in range(n_blocks):
                role_label = st.selectbox(
                    f"Bloc {i+1}",
                    list(roles_map.keys()),
                    key=f"cfg_role_{i}",
                )
                block_roles.append(roles_map[role_label])

            if st.button("🔍 Prévisualiser le parsing", key="btn_preview"):
                items = parse_text_configured(raw, split_mode, n_blocks, block_roles)
                st.session_state.batch = items
                st.session_state.batch_idx = 0
                st.session_state.verdict = None
                st.success(f"✅ {len(items)} items parseés.")
                _show_batch_preview(items)

        else:
            # --- Q&R document (Questions/Réponses) ---
            st.markdown("#### Parsing du document Q&R")
            st.caption(
                "Le document doit contenir des sections « ## Questions » et/ou "
                "« ## Réponses attendues » avec des entrées numérotées "
                "(**Question N.** / **Réponse N.**). Les paires sont appariées par numéro."
            )
            if st.button("🔍 Parser le document Q&R", key="btn_parse_qr"):
                items = parse_qa_text(raw)
                if items:
                    st.session_state.batch = items
                    st.session_state.batch_idx = 0
                    st.session_state.verdict = None
                    st.success(f"✅ {len(items)} items parseés (Q&R).")
                    _show_batch_preview(items)
                else:
                    st.warning("Aucune question détectée dans le document. "
                                "Vérifiez le format : il faut des entrées **Question N.**")

    st.divider()

    # --- Récapitulatif ---
    st.subheader("📊 Récapitulatif")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Modèle juge", st.session_state.model_juge[:30])
    with col2:
        st.metric("Thème", st.session_state.theme[:30])
    with col3:
        st.metric("Items en batch", len(st.session_state.get("batch", [])))

    mode_ab = "B (red flags)" if st.session_state.judge_hors_reco else "A (dét. seule)"
    st.caption(f"Mode jugement hors-reco : **{mode_ab}**")


def _show_batch_preview(items: list[dict]) -> None:
    """Affiche un aperçu du batch chargé."""
    if not items:
        return
    with st.expander("Aperçu du batch (premiers 3 items)", expanded=True):
        for idx, item in enumerate(items[:3], 1):
            st.markdown(f"**Item {item.get('id', idx)}**")
            if item.get("vignette"):
                st.caption(f"Vignette : {item['vignette'][:100]}…")
            if item.get("reponse_a"):
                st.caption(f"Réponse A : {item['reponse_a'][:80]}…")
            if item.get("reponse_b"):
                st.caption(f"Réponse B : {item['reponse_b'][:80]}…")
            if item.get("verite"):
                st.caption(f"Vérité : {item['verite'][:80]}…")
            st.divider()
        if len(items) > 3:
            st.caption(f"… et {len(items) - 3} autres items.")


# ---------------------------------------------------------------------------
# Page : Agrégation
# ---------------------------------------------------------------------------
def draw_aggregation() -> None:
    """Agrégation des avis humains."""
    st.header("📊 Agrégation des avis humains")

    df = load_avis()
    if df.empty:
        st.info("Aucun avis enregistré pour le moment.")
        return

    st.success(f"**{len(df)} avis** enregistrés.")

    # --- Métriques globales ---
    st.subheader("Métriques globales")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Score moyen (juge)", f"{df['score_overall'].mean():.1f}"
                  if "score_overall" in df and not df["score_overall"].isna().all() else "–")
    with c2:
        if "accord_global" in df:
            n_accord = (df["accord_global"] == "Accord").sum()
            st.metric("Accord global", f"{n_accord}/{len(df)}")
    with c3:
        nda_count = sum(
            (df[c] == "NDA").sum() for c in df.columns if c.startswith("accord_")
        )
        st.metric("Réponses NDA (total)", f"{nda_count}")

    st.divider()

    # --- Accord par dimension ---
    st.subheader("Accord par dimension du juge")
    accord_cols = [c for c in df.columns if c.startswith("accord_")]
    if accord_cols:
        fig_data = []
        for col in accord_cols:
            vc = df[col].value_counts()
            for val, cnt in vc.items():
                if val in ("", None, "NDA"):
                    continue
                fig_data.append({"dimension": col.replace("accord_", ""),
                                 "réponse": val, "count": int(cnt)})
        if fig_data:
            df_fig = pd.DataFrame(fig_data)
            chart = (
                alt.Chart(df_fig)
                .mark_bar(fill="#4488ff")
                .encode(
                    x=alt.X("count:Q", title="Nombre"),
                    y=alt.Y("dimension:N", title="Dimension"),
                    color=alt.Color("réponse:N", title="Avis"),
                    tooltip=["dimension", "réponse", "count"],
                )
                .properties(height=300)
            )
            st.altair_chart(chart, use_container_width=True)

    st.divider()

    # --- Distribution des scores ---
    st.subheader("Distribution des scores (juge)")
    if "score_overall" in df and not df["score_overall"].isna().all():
        df_plot = df.dropna(subset=["score_overall"])
        if not df_plot.empty:
            chart2 = (
                alt.Chart(df_plot)
                .mark_bar(fill="#ff8844")
                .encode(
                    x=alt.X("score_overall:Q", title="Score global", bin=alt.Bin(maxbins=10)),
                    y=alt.Y("count():Q", title="Nombre"),
                )
                .properties(height=250)
            )
            st.altair_chart(chart2, use_container_width=True)

    st.divider()

    # --- Table brute ---
    with st.expander("Table brute (CSV)", expanded=False):
        st.dataframe(df, use_container_width=True)
        st.download_button(
            "⬇️ Télécharger le CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name="avis_humain.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# Page : Aide
# ---------------------------------------------------------------------------
def draw_help() -> None:
    """Page d'aide et de documentation."""
    st.header("❓ Aide")
    st.markdown("""
    ### Principe

    Cette application permet de **valider un LLM as a judge** : un modèle de langage
    (JugeV2) évalue la qualité d'une réponse clinique, et un humain évalue
    la qualité de ce jugement.

    ### Workflow

    1. **Configuration** : choisir le modèle juge, le mode (A/B), importer des données.
    2. **Évaluation** :
       - La vignette et la réponse sont affichées (condensées en haut).
       - La recommandation de référence est présélectionnée (modifiable).
       - Le juge LLM produit son verdict (côté gauche).
       - L'humain valide le juge (côté droit) : accord/désaccord par section (Éléments initiaux, Conclusion, Citation) + accord global.
       - L'avis est enregistré dans `avis_humain.csv`.
    3. **Agrégation** : visualisation des métriques et de la convergence des avis.

    ### Options A / B

    | Mode | Description |
    |------|-------------|
    | **A** | Le juge détecte les éléments hors-recommandation mais **ne les juge pas**. |
    | **B** | Le juge détecte **et** identifie les red flags (éléments faux ET dangereux). |

    ### Format d'import texte

    Chaque item est séparé par des lignes vides (ou `---`).
    Dans chaque item, les blocs sont séparés par des lignes vides.
    Vous assignez un rôle à chaque position (vignette, réponse A, réponse B, vérité).

    ### Fichier CSV

    Les avis sont stockés dans `avis_humain.csv` (même répertoire que `app.py`).
    Colonne `timestamp` (ISO 8601 UTC) pour le tri.
    """)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="LLM as a Judge — SFAR",
        page_icon="🧪",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session()
    draw_sidebar()

    page = st.session_state.page
    if page == "Évaluation":
        draw_evaluation()
    elif page == "Configuration":
        draw_configuration()
    elif page == "Agrégation":
        draw_aggregation()
    elif page == "Aide":
        draw_help()


if __name__ == "__main__":
    main()
else:
    main()
