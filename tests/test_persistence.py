"""Tests unitarios para la capa de persistencia (src/storage/persistence.py)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.storage.persistence import (
    ModelRepository,
    delete_model_bundle,
    list_saved_models,
    load_model_bundle,
    save_model_bundle,
)


def _sample_training_data() -> tuple[np.ndarray, np.ndarray]:
    """Genera un pequeño conjunto sintético determinista para tests rápidos."""
    rng = np.random.default_rng(42)
    x_data = rng.normal(size=(40, 3))
    y_data = 25000.0 + 120.0 * x_data[:, 0] - 45.0 * x_data[:, 1] + 15.0 * x_data[:, 2]
    return x_data, y_data


class TestModelRepository:
    """Suite de pruebas unitarias para ModelRepository y sus funciones de módulo."""

    def test_save_and_load_linear_model(self, tmp_path: Path) -> None:
        """Verifica guardado y carga de LinearRegression con metadatos completos."""
        x_data, y_data = _sample_training_data()
        model = LinearRegression().fit(x_data, y_data)
        metadata = {
            "best_model_name": "LinearRegression",
            "best_metrics": {
                "MAE": np.float64(121.02),
                "RMSE": np.float64(156.75),
                "MAPE": np.float64(0.3963),
            },
            "feature_columns": ["lag_1", "lag_12", "hour_sin"],
            "trained_rows": 112032,
            "retrain_history": [],
        }

        saved_path_str = save_model_bundle(
            model=model,
            metadata=metadata,
            model_name="LinearRegression_v1",
            folder=tmp_path,
        )
        saved_joblib = Path(saved_path_str)
        saved_json = saved_joblib.with_suffix(".json")

        assert saved_joblib.is_file()
        assert saved_json.is_file()

        loaded_model, loaded_meta = load_model_bundle(
            model_name="LinearRegression_v1",
            folder=tmp_path,
        )

        assert np.allclose(model.predict(x_data[:5]), loaded_model.predict(x_data[:5]))
        assert loaded_meta["model_name"] == "LinearRegression_v1"
        assert loaded_meta["best_model_name"] == "LinearRegression"
        assert loaded_meta["best_metrics"] == {
            "MAE": 121.02,
            "RMSE": 156.75,
            "MAPE": 0.3963,
        }
        assert loaded_meta["time_step"] == "5 min"
        assert loaded_meta["target_variable"] == "Real"
        assert loaded_meta["feature_columns"] == ["lag_1", "lag_12", "hour_sin"]
        assert loaded_meta["trained_rows"] == 112032
        assert isinstance(loaded_meta["hyperparameters"], dict)
        assert loaded_meta["hyperparameters"]["fit_intercept"] is True

    def test_save_pipeline_ridge_serializes_hyperparameters(
        self,
        tmp_path: Path,
    ) -> None:
        """Verifica serialización JSON segura de un Pipeline(StandardScaler, Ridge)."""
        x_data, y_data = _sample_training_data()
        pipeline = make_pipeline(StandardScaler(), Ridge(alpha=2.5)).fit(x_data, y_data)
        repo = ModelRepository(folder=tmp_path)

        saved_path = Path(
            repo.save(
                model=pipeline,
                metadata={
                    "best_model_name": "Ridge",
                    "best_metrics": {"MAE": 121.12, "RMSE": 156.89, "MAPE": 0.3966},
                    "feature_columns": ["lag_1", "lag_12", "hour_sin"],
                    "trained_rows": 112032,
                },
                model_name="Ridge Pipeline v1",
            )
        )
        json_path = saved_path.with_suffix(".json")
        raw_meta = json.loads(json_path.read_text(encoding="utf-8"))

        assert raw_meta["model_name"] == "Ridge_Pipeline_v1"
        assert raw_meta["hyperparameters"]["ridge__alpha"] == 2.5
        assert raw_meta["hyperparameters"]["standardscaler"] == "StandardScaler()"
        assert raw_meta["hyperparameters"]["ridge"] == "Ridge(alpha=2.5)"

        loaded_model, _ = repo.load("Ridge_Pipeline_v1")
        assert np.allclose(pipeline.predict(x_data[:5]), loaded_model.predict(x_data[:5]))

    def test_list_saved_models_order_desc(self, tmp_path: Path) -> None:
        """Comprueba que list_saved_models ordena del más reciente al más antiguo."""
        x_data, y_data = _sample_training_data()
        model = LinearRegression().fit(x_data, y_data)
        base_meta = {
            "best_model_name": "LinearRegression",
            "best_metrics": {"MAE": 100.0, "RMSE": 120.0, "MAPE": 0.35},
            "feature_columns": ["lag_1"],
            "trained_rows": 40,
        }

        save_model_bundle(model, base_meta, model_name="modelo_antiguo", folder=tmp_path)
        time.sleep(0.02)
        save_model_bundle(model, base_meta, model_name="modelo_reciente", folder=tmp_path)

        models = list_saved_models(folder=tmp_path)
        assert [item["model_name"] for item in models] == [
            "modelo_reciente",
            "modelo_antiguo",
        ]
        assert models[0]["saved_at"] > models[1]["saved_at"]

    def test_delete_model_bundle(self, tmp_path: Path) -> None:
        """Comprueba borrado completo de .joblib/.json y retorno False si no existe."""
        x_data, y_data = _sample_training_data()
        model = LinearRegression().fit(x_data, y_data)
        saved_joblib = Path(
            save_model_bundle(
                model=model,
                metadata={"best_model_name": "LinearRegression"},
                model_name="modelo_temporal",
                folder=tmp_path,
            )
        )
        saved_json = saved_joblib.with_suffix(".json")

        assert saved_joblib.is_file()
        assert saved_json.is_file()

        assert delete_model_bundle("modelo_temporal", folder=tmp_path) is True
        assert not saved_joblib.exists()
        assert not saved_json.exists()
        assert delete_model_bundle("modelo_temporal", folder=tmp_path) is False

    def test_load_nonexistent_or_corrupt_model_raises(self, tmp_path: Path) -> None:
        """Verifica FileNotFoundError en modelo ausente y error controlado si está corrupto."""
        with pytest.raises(FileNotFoundError):
            load_model_bundle("modelo_inexistente", folder=tmp_path)

        # Caso 1: archivo .json corrupto junto a un .joblib válido
        x_data, y_data = _sample_training_data()
        model = LinearRegression().fit(x_data, y_data)
        joblib_path = Path(
            save_model_bundle(
                model=model,
                metadata={"best_model_name": "LinearRegression"},
                model_name="modelo_json_corrupto",
                folder=tmp_path,
            )
        )
        joblib_path.with_suffix(".json").write_text("{json invalido", encoding="utf-8")

        with pytest.raises(json.JSONDecodeError):
            load_model_bundle("modelo_json_corrupto", folder=tmp_path)

        # Caso 2: archivo .joblib corrupto junto a un .json válido
        corrupt_joblib = tmp_path / "modelo_joblib_corrupto.joblib"
        corrupt_json = tmp_path / "modelo_joblib_corrupto.json"
        corrupt_joblib.write_bytes(b"esto no es un archivo joblib valido")
        corrupt_json.write_text('{"model_name": "modelo_joblib_corrupto"}', encoding="utf-8")

        with pytest.raises(Exception):
            load_model_bundle("modelo_joblib_corrupto", folder=tmp_path)

    def test_sanitize_model_name_rejects_empty_or_invalid(self) -> None:
        """Comprueba la sanitización de nombres y rechazo de cadenas vacías o inválidas."""
        assert ModelRepository.sanitize_model_name("Modelo REE v1") == "Modelo_REE_v1"
        assert ModelRepository.sanitize_model_name("../ruta/insegura") == "ruta_insegura"

        for invalid_name in ("", "   ", "...", "///"):
            with pytest.raises(ValueError):
                ModelRepository.sanitize_model_name(invalid_name)
