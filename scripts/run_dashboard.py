import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import streamlit.web.cli as stcli
    sys.argv = ["streamlit", "run", str(ROOT / "app" / "dashboard.py"), "--server.port=8502", "--server.headless=true"]
    stcli.main()
except Exception as e:
    import traceback
    traceback.print_exc()
