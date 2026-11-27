"""Points d'entrée en ligne de commande."""
from __future__ import annotations

import pathlib
import sys


def app() -> None:
    """Lance l'appli Streamlit (les options sont transmises à `streamlit run`)."""
    from streamlit.web import cli as stcli

    script = pathlib.Path(__file__).resolve().parent / "app.py"
    sys.argv = ["streamlit", "run", str(script), *sys.argv[1:]]
    sys.exit(stcli.main())
