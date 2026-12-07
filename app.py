"""
Streamlit Community Cloud Entry Point Alias (`app.py`).
Delegates execution on every Streamlit rerun to `streamlit_app.py`.
"""

import runpy
import sys
from pathlib import Path

_ROOT_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _ROOT_DIR / "backend"

# Keep backend ahead of root on sys.path so `import app.*` resolves to backend/app, not app.py
if str(_BACKEND_DIR) in sys.path:
    sys.path.remove(str(_BACKEND_DIR))
sys.path.insert(0, str(_BACKEND_DIR))

_APP_PATH = _ROOT_DIR / "streamlit_app.py"
runpy.run_path(str(_APP_PATH), run_name="__main__")
