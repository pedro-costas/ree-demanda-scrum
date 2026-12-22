from pathlib import Path
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest


@pytest.mark.integration
class TestStreamlitApp:
    """Pruebas automatizadas de renderizado de la interfaz Streamlit."""

    APP_PATH = Path(__file__).resolve().parents[1] / "src/ui/app.py"

    def test_app_renders_without_exceptions(self):
        at = AppTest.from_file(str(self.APP_PATH), default_timeout=30).run()
        assert not at.exception
        assert len(at.title) >= 1

    def test_app_handles_short_dataset_prediction_error(self):
        at = AppTest.from_file(str(self.APP_PATH), default_timeout=30).run()
        assert not at.exception

        short_df = pd.DataFrame(
            {
                "Hora": pd.date_range("2025-01-01", periods=100, freq="5min"),
                "Real": [25000.0] * 100,
                "Programada": [24900.0] * 100,
                "Prevista": [24950.0] * 100,
            }
        )
        at.session_state["df_loaded"] = short_df
        at.run()

        assert not at.exception
