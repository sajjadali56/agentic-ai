"""Headless smoke test: renders every registered page and fails on exceptions.

Run:  pipenv run python tests/smoke_test.py
"""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ui.registry import MODULES  # noqa: E402


def check(page: str | None) -> bool:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.run()
    if page:
        app.switch_page(page)
        app.run()
    label = page or "views/home.py"
    if app.exception:
        print(f"FAIL {label}")
        for error in app.exception:
            print("   ", error.message)
        return False
    print(f"ok   {label}")
    return True


if __name__ == "__main__":
    results = [check(None), *(check(m.script) for m in MODULES)]
    sys.exit(0 if all(results) else 1)
