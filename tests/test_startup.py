import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class StartupTests(unittest.TestCase):
    def test_home_with_previous_dashboard_module(self):
        # A running server may still have the pre-Home module in memory.
        previous = ModuleType("modules.dashboard")
        previous.show_chart = lambda fig, key: None
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        with patch.dict(sys.modules, {"modules.dashboard": previous}):
            app = AppTest.from_file(str(app_path), default_timeout=60).run()
            self.assertFalse(app.exception)
            start = next(button for button in app.button if button.label == "Get started")
            start.click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state.page, "Upload Data")
