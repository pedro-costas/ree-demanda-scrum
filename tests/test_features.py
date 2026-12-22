import numpy as np
import pandas as pd
import pytest

from src.models.features import FEATURE_COLUMNS, build_features


def _make_synthetic_demand_df(n_rows: int) -> pd.DataFrame:
    """Genera una serie temporal sintética cada 5 min con demanda realista."""
    rng = np.random.default_rng(42)
    t = np.arange(n_rows)
    real = 28000.0 + 3000.0 * np.sin(2 * np.pi * t / 288.0) + rng.normal(0, 50.0, size=n_rows)
    prevista = real + rng.normal(0, 80.0, size=n_rows)
    programada = real + rng.normal(0, 100.0, size=n_rows)

    return pd.DataFrame(
        {
            "Hora": pd.date_range("2025-01-01 00:00", periods=n_rows, freq="5min"),
            "Real": real,
            "Prevista": prevista,
            "Programada": programada,
        }
    )


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    return _make_synthetic_demand_df(2500)


class TestTimeSeriesFeatures:
    def test_build_features_columns_and_no_nans(self, synthetic_df):
        df_feat, feature_cols = build_features(synthetic_df)

        assert feature_cols == FEATURE_COLUMNS
        for col in feature_cols:
            assert col in df_feat.columns

        # No deben usarse Prevista ni Programada como predictoras
        assert "Prevista" not in feature_cols
        assert "Programada" not in feature_cols

        # Sin valores nulos tras recortar las primeras 2016 filas (lag_2016)
        assert not df_feat[feature_cols].isna().any().any()
        assert not df_feat.isna().any().any()
        assert len(df_feat) == len(synthetic_df) - 2016

    def test_build_features_insufficient_rows_raises(self):
        short_df = _make_synthetic_demand_df(500)

        with pytest.raises(ValueError, match="2016"):
            build_features(short_df)

    def test_rolling_and_lag_no_data_leakage(self, synthetic_df):
        df_feat, _ = build_features(synthetic_df)

        row = df_feat.iloc[10]
        row_time = row["Hora"]

        prev_5min = row_time - pd.Timedelta(minutes=5)
        expected_lag_1 = synthetic_df.loc[synthetic_df["Hora"] == prev_5min, "Real"].iloc[0]
        assert row["lag_1"] == pytest.approx(expected_lag_1)

        prev_1h = row_time - pd.Timedelta(minutes=60)
        expected_lag_12 = synthetic_df.loc[synthetic_df["Hora"] == prev_1h, "Real"].iloc[0]
        assert row["lag_12"] == pytest.approx(expected_lag_12)

        prev_24h = row_time - pd.Timedelta(days=1)
        expected_lag_288 = synthetic_df.loc[synthetic_df["Hora"] == prev_24h, "Real"].iloc[0]
        assert row["lag_288"] == pytest.approx(expected_lag_288)

        # rolling_mean_12 debe usar las 12 muestras estrictamente anteriores a row_time
        past_mask = (
            (synthetic_df["Hora"] >= row_time - pd.Timedelta(minutes=60))
            & (synthetic_df["Hora"] < row_time)
        )
        past_window = synthetic_df.loc[past_mask, "Real"]
        assert len(past_window) == 12
        assert row["rolling_mean_12"] == pytest.approx(past_window.mean())
