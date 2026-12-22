from pathlib import Path
import pytest

from src.controller import AppController


@pytest.mark.integration
class TestEndToEndPipeline:
    """Pruebas de integración extremo a extremo con los CSV reales de REE."""

    DATA_DIR = Path("data")
    PREVISION_CSV = DATA_DIR / "Dataset_Prevision_Demanda.csv"
    OPTIMIZACION_CSV = DATA_DIR / "Dataset_Optimizacion_Demanda.csv"

    def _cleanup_model_files(self, base_name: str) -> None:
        models_dir = Path("saved_models")
        if models_dir.exists():
            for artifact in models_dir.glob(f"{base_name}*"):
                artifact.unlink(missing_ok=True)

    def test_full_training_save_load_predict_cycle(self, tmp_path: Path):
        if not self.PREVISION_CSV.exists():
            pytest.skip(f"No se encuentra el dataset: {self.PREVISION_CSV}")

        controller = AppController()
        if hasattr(controller, "models_dir"):
            controller.models_dir = tmp_path
        if hasattr(controller, "repository") and hasattr(controller.repository, "models_dir"):
            controller.repository.models_dir = tmp_path

        df, summary = controller.cargar_datos(str(self.PREVISION_CSV))
        assert len(df) > 2016
        assert summary["rows"] == len(df)

        result = controller.entrenar_y_optimizar(
            df,
            selected_models=["LinearRegression", "Ridge"],
        )
        assert result["best_metrics"]["MAPE"] < 2.0

        model_name = "test_integration_demand_model"
        try:
            saved_ref = controller.guardar_modelo(result, custom_name=model_name)
            saved_name = Path(saved_ref).stem

            modelos = controller.listar_modelos()
            assert any(saved_name in str(m) for m in modelos)

            model, metadata = controller.cargar_modelo(saved_name)
            assert model is not None
            assert "hyperparameters" in metadata

            tail_df = df.tail(3000)
            preds = controller.predecir_con_modelo(saved_name, tail_df)
            assert len(preds) > 0
        finally:
            self._cleanup_model_files(model_name)

    def test_retraining_with_optimization_dataset(self, tmp_path: Path):
        if not self.PREVISION_CSV.exists() or not self.OPTIMIZACION_CSV.exists():
            pytest.skip("Faltan uno o ambos datasets reales en data/")

        controller = AppController()
        if hasattr(controller, "models_dir"):
            controller.models_dir = tmp_path
        if hasattr(controller, "repository") and hasattr(controller.repository, "models_dir"):
            controller.repository.models_dir = tmp_path

        df_base, _ = controller.cargar_datos(str(self.PREVISION_CSV))
        result = controller.entrenar_y_optimizar(
            df_base,
            selected_models=["LinearRegression", "Ridge"],
        )
        model_name = "test_retrain_model"
        try:
            saved_ref = controller.guardar_modelo(result, custom_name=model_name)
            saved_name = Path(saved_ref).stem

            df_opt, _ = controller.cargar_datos(str(self.OPTIMIZACION_CSV))
            retrain_res = controller.reentrenar_modelo(saved_name, df_opt)

            assert "previous_metrics" in retrain_res
            metrics = retrain_res.get("metrics") or retrain_res.get("new_metrics") or retrain_res.get("best_metrics")
            assert metrics is not None
            assert metrics["MAPE"] < 2.0
        finally:
            self._cleanup_model_files(model_name)
