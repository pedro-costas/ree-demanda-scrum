import numpy as np
import pandas as pd
import pytest

from src.models.trainer import predict_with_model, retrain_model, train_and_optimize

CONTRACT_KEYS = {
    "best_model_name",
    "best_model",
    "best_metrics",
    "comparison_table",
    "predictions_df",
    "feature_columns",
    "trained_rows",
}


def _make_synthetic_demand_df(n_rows: int) -> pd.DataFrame:
    """Genera una serie temporal sintética con ciclo diario para entrenar rápido en CI."""
    rng = np.random.default_rng(123)
    t = np.arange(n_rows)
    real = 29000.0 + 3500.0 * np.sin(2 * np.pi * t / 288.0) + rng.normal(0, 40.0, size=n_rows)
    prevista = real + rng.normal(0, 70.0, size=n_rows)
    programada = real + rng.normal(0, 90.0, size=n_rows)

    return pd.DataFrame(
        {
            "Hora": pd.date_range("2025-01-01 00:00", periods=n_rows, freq="5min"),
            "Real": real,
            "Prevista": prevista,
            "Programada": programada,
        }
    )


@pytest.fixture(scope="class")
def synthetic_df() -> pd.DataFrame:
    return _make_synthetic_demand_df(2500)


@pytest.fixture(scope="class")
def training_result(synthetic_df) -> dict:
    return train_and_optimize(
        synthetic_df,
        selected_models=["LinearRegression", "Ridge"],
        test_size=0.2,
        use_rolling_window=False,
    )


class TestModelTrainer:
    def test_train_and_optimize_contract_and_metrics(self, synthetic_df, training_result):
        assert set(training_result.keys()) == CONTRACT_KEYS
        assert training_result["best_model_name"] in {"LinearRegression", "Ridge"}
        assert training_result["best_model"] is not None
        assert training_result["trained_rows"] == len(synthetic_df) - 2016
        assert len(training_result["feature_columns"]) == 14

        comparison = training_result["comparison_table"]
        assert list(comparison.columns) == ["Modelo", "MAE", "RMSE", "MAPE"]
        assert len(comparison) == 2

        metrics = training_result["best_metrics"]
        assert metrics["MAE"] >= 0
        assert metrics["RMSE"] >= 0
        assert metrics["MAPE"] >= 0

    def test_chronological_split_order(self, synthetic_df, training_result):
        pred_df = training_result["predictions_df"]
        pred_times = pd.to_datetime(pred_df["Hora"]).reset_index(drop=True)

        assert len(pred_times) > 0
        assert pred_times.is_monotonic_increasing

        expected_tail = synthetic_df["Hora"].iloc[-len(pred_times):].reset_index(drop=True)
        assert pred_times.equals(expected_tail)

    def test_predict_with_model_output_columns(self, synthetic_df, training_result):
        preds = predict_with_model(
            training_result["best_model"],
            synthetic_df,
            training_result["feature_columns"],
        )

        expected_cols = ["Hora", "Real", "Prevista", "Programada", "Prediccion"]
        assert list(preds.columns) == expected_cols
        assert len(preds) == training_result["trained_rows"]
        assert not preds["Prediccion"].isna().any()

    def test_retrain_model_returns_valid_bundle(self, training_result):
        extended_df = _make_synthetic_demand_df(2800)

        retrained = retrain_model(
            training_result["best_model"],
            extended_df,
            model_name=training_result["best_model_name"],
            test_size=0.2,
        )

        assert set(retrained.keys()) == CONTRACT_KEYS
        assert retrained["best_model_name"] == training_result["best_model_name"]
        assert retrained["best_model"] is not None
        assert retrained["trained_rows"] == len(extended_df) - 2016
        assert retrained["best_metrics"]["MAE"] >= 0
        assert retrained["best_metrics"]["RMSE"] >= 0
        assert retrained["best_metrics"]["MAPE"] >= 0
