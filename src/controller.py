"""Capa de control e integración de la aplicación REE (patrones Facade y Strategy)."""

from __future__ import annotations

import importlib
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any, Protocol

import pandas as pd

from src.data.loader import get_dataset_summary, load_demand_csv
from src.storage.persistence import DEFAULT_MODELS_FOLDER, ModelRepository


class TrainerStrategy(Protocol):
    """Contrato de interfaz (Strategy) para el módulo de entrenamiento ML.

    Define las tres operaciones que debe proporcionar cualquier estrategia de
    entrenamiento compatible con ``AppController`` (por defecto
    ``src.models.trainer``).
    """

    def train_and_optimize(
        self,
        df: pd.DataFrame,
        selected_models: list[str] | None = None,
        test_size: float = 0.2,
        use_rolling_window: bool = False,
    ) -> dict[str, Any]:
        """Entrena, evalúa y selecciona el mejor modelo de demanda."""

    def retrain_model(
        self,
        existing_model: Any,
        new_df: pd.DataFrame,
        model_name: str,
        test_size: float = 0.2,
    ) -> dict[str, Any]:
        """Reentrena un modelo existente con un nuevo conjunto de datos."""

    def predict_with_model(
        self,
        model: Any,
        df: pd.DataFrame,
        feature_columns: list[str],
    ) -> pd.DataFrame:
        """Genera predicciones sobre ``df`` usando un modelo entrenado."""


class AppController:
    """Controlador principal de la aplicación de predicción de demanda REE.

    Aplica dos patrones de diseño complementarios:
        - **Facade:** ofrece a la interfaz gráfica (``src/ui/app.py``) un único
          punto de entrada de alto nivel, ocultando los detalles de carga de
          datos, persistencia en disco y ejecución de modelos.
        - **Strategy:** permite inyectar o intercambiar dinámicamente la
          estrategia de entrenamiento (``trainer_module``) y los modelos
          seleccionados (``selected_models``), cargando ``src.models.trainer``
          de forma diferida (*lazy import*) para desacoplar su instanciación.

    Attributes:
        repository: Instancia de ``ModelRepository`` encargada de la
            persistencia de modelos y metadatos.
        default_selected_models: Lista opcional de modelos por defecto para
            el entrenamiento cuando no se especifica otra en la llamada.
    """

    def __init__(
        self,
        models_folder: str | Path = DEFAULT_MODELS_FOLDER,
        repository: ModelRepository | None = None,
        trainer_module: TrainerStrategy | Any | None = None,
        default_selected_models: list[str] | None = None,
    ) -> None:
        """Inicializa el controlador sin requerir que exista ``trainer.py``.

        Args:
            models_folder: Directorio base para persistencia si no se inyecta
                un ``ModelRepository`` explícito.
            repository: Instancia opcional de ``ModelRepository`` (inyección de
                dependencias).
            trainer_module: Módulo u objeto estrategia opcional compatible con
                ``TrainerStrategy``. Si es ``None``, se importa de forma
                diferida ``src.models.trainer`` al ejecutar operaciones ML.
            default_selected_models: Subconjunto opcional de modelos a entrenar
                por defecto cuando ``selected_models`` no se indique.
        """
        self.repository: ModelRepository = (
            repository if repository is not None else ModelRepository(folder=models_folder)
        )
        self._trainer_module: TrainerStrategy | Any | None = trainer_module
        self.default_selected_models: list[str] | None = (
            list(default_selected_models)
            if default_selected_models is not None
            else None
        )

    def set_trainer_strategy(
        self,
        trainer_module: TrainerStrategy | Any | None,
    ) -> None:
        """Cambia en tiempo de ejecución la estrategia de entrenamiento.

        Args:
            trainer_module: Nueva estrategia/módulo compatible con
                ``TrainerStrategy``, o ``None`` para volver a la carga diferida
                de ``src.models.trainer``.
        """
        self._trainer_module = trainer_module

    def _get_trainer(self) -> TrainerStrategy | Any:
        """Obtiene la estrategia de entrenamiento activa mediante lazy import.

        Returns:
            TrainerStrategy | Any: Módulo u objeto estrategia listo para usar.

        Raises:
            ImportError: Si no se inyectó ``trainer_module`` y el módulo
                ``src.models.trainer`` aún no está disponible.
        """
        if self._trainer_module is not None:
            return self._trainer_module

        try:
            self._trainer_module = importlib.import_module("src.models.trainer")
        except ModuleNotFoundError as exc:
            raise ImportError(
                "No se encontró el módulo 'src.models.trainer'. Asegúrate de "
                "que esté implementado o inyecta un 'trainer_module' en "
                "AppController."
            ) from exc

        return self._trainer_module

    def cargar_datos(
        self,
        file_or_path: str | Path | IO[Any],
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Carga, valida y resume un archivo CSV de demanda eléctrica.

        Args:
            file_or_path: Ruta al CSV en disco o flujo en memoria (por ejemplo,
                ``UploadedFile`` de Streamlit).

        Returns:
            tuple[pd.DataFrame, dict[str, Any]]: Tupla ``(df, summary)`` con el
            DataFrame limpio y su resumen estadístico/temporal.
        """
        df = load_demand_csv(file_or_path)
        summary = get_dataset_summary(df)
        return df, summary

    def obtener_modelos_disponibles(self) -> list[str]:
        """Devuelve la lista de modelos soportados por la estrategia activa.

        Returns:
            list[str]: Nombres de algoritmos disponibles para entrenamiento.
        """
        trainer = self._get_trainer()
        available = getattr(
            trainer,
            "AVAILABLE_MODELS",
            ["LinearRegression", "Ridge", "RandomForest", "HistGradientBoosting"],
        )
        return [str(name) for name in available]

    def entrenar_y_optimizar(
        self,
        df: pd.DataFrame,
        selected_models: list[str] | None = None,
        test_size: float = 0.2,
        use_rolling_window: bool = False,
    ) -> dict[str, Any]:
        """Entrena los modelos seleccionados y devuelve el mejor resultado.

        Args:
            df: DataFrame de demanda previamente validado.
            selected_models: Lista opcional de nombres de modelos a entrenar.
                Si es ``None``, se usa ``self.default_selected_models``.
            test_size: Proporción temporal reservada para validación/test.
            use_rolling_window: Si es ``True``, activa validación con ventana
                deslizante (*rolling window*).

        Returns:
            dict[str, Any]: Diccionario ``resultado`` conforme al contrato
            común del proyecto.
        """
        trainer = self._get_trainer()
        models_to_train = (
            selected_models
            if selected_models is not None
            else self.default_selected_models
        )
        return trainer.train_and_optimize(
            df=df,
            selected_models=models_to_train,
            test_size=test_size,
            use_rolling_window=use_rolling_window,
        )

    def guardar_modelo(
        self,
        result: dict[str, Any],
        custom_name: str,
        retrain_history: list[dict[str, Any]] | None = None,
    ) -> str:
        """Persiste en el repositorio el modelo ganador de un entrenamiento.

        Args:
            result: Diccionario ``resultado`` devuelto por
                ``entrenar_y_optimizar`` o ``reentrenar_modelo``.
            custom_name: Nombre personalizado bajo el cual almacenar el bundle.
            retrain_history: Historial opcional de reentrenamientos previos. Si
                es ``None``, se conserva el historial presente en ``result`` (si
                existe) o una lista vacía.

        Returns:
            str: Ruta al archivo ``.joblib`` guardado.

        Raises:
            ValueError: Si ``result`` no incluye la clave ``best_model``.
        """
        if "best_model" not in result or result["best_model"] is None:
            raise ValueError(
                "El diccionario de resultado no contiene un modelo entrenado "
                "en la clave 'best_model'."
            )

        history = (
            list(retrain_history)
            if retrain_history is not None
            else list(result.get("retrain_history") or [])
        )

        metadata: dict[str, Any] = {
            "best_model_name": result.get("best_model_name", ""),
            "best_metrics": dict(result.get("best_metrics", {})),
            "feature_columns": list(result.get("feature_columns", [])),
            "trained_rows": int(result.get("trained_rows", 0)),
            "retrain_history": history,
        }
        for optional_key in ("hyperparameters", "time_step", "target_variable"):
            if optional_key in result and result[optional_key] is not None:
                metadata[optional_key] = result[optional_key]

        return self.repository.save(
            model=result["best_model"],
            metadata=metadata,
            model_name=custom_name,
        )

    def listar_modelos(self) -> list[dict[str, Any]]:
        """Lista los metadatos de todos los modelos almacenados.

        Returns:
            list[dict[str, Any]]: Lista de metadatos ordenada por fecha de
            guardado descendente.
        """
        return self.repository.list_models()

    def cargar_modelo(self, model_name: str) -> tuple[Any, dict[str, Any]]:
        """Recupera un modelo entrenado y sus metadatos del repositorio.

        Args:
            model_name: Nombre del modelo guardado.

        Returns:
            tuple[Any, dict[str, Any]]: Tupla ``(model, metadata)``.
        """
        return self.repository.load(model_name=model_name)

    def eliminar_modelo(self, model_name: str) -> bool:
        """Elimina un modelo guardado y sus metadatos del repositorio.

        Args:
            model_name: Nombre del modelo a eliminar.

        Returns:
            bool: ``True`` si se eliminó algún archivo; ``False`` en caso
            contrario.
        """
        return self.repository.delete(model_name=model_name)

    def predecir_con_modelo(
        self,
        model_name: str,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Carga un modelo persistido y genera predicciones sobre un dataset.

        Args:
            model_name: Nombre del modelo guardado a utilizar.
            df: DataFrame de demanda sobre el que predecir.

        Returns:
            pd.DataFrame: DataFrame con las predicciones generadas por la
            estrategia de entrenamiento.
        """
        model, metadata = self.repository.load(model_name=model_name)
        feature_columns: list[str] = list(metadata.get("feature_columns", []))
        trainer = self._get_trainer()
        return trainer.predict_with_model(
            model=model,
            df=df,
            feature_columns=feature_columns,
        )

    def reentrenar_modelo(
        self,
        model_name: str,
        new_df: pd.DataFrame,
        test_size: float = 0.2,
    ) -> dict[str, Any]:
        """Reentrena un modelo guardado con nuevos datos y conserva su historial.

        Carga el modelo y sus metadatos previos, ejecuta el reentrenamiento con
        la estrategia activa y adjunta al resultado ``previous_metrics`` y el
        ``retrain_history`` actualizado para facilitar la comparativa
        *Antes vs Después* en la interfaz gráfica.

        Args:
            model_name: Nombre del modelo guardado que se desea reentrenar.
            new_df: Nuevo DataFrame de demanda eléctrica para el reentrenamiento.
            test_size: Proporción temporal reservada para evaluación.

        Returns:
            dict[str, Any]: Diccionario ``resultado`` enriquecido con las claves
            ``previous_metrics`` y ``retrain_history``.
        """
        existing_model, previous_metadata = self.repository.load(
            model_name=model_name
        )
        base_model_name = str(
            previous_metadata.get("best_model_name") or model_name
        )

        trainer = self._get_trainer()
        raw_result = trainer.retrain_model(
            existing_model=existing_model,
            new_df=new_df,
            model_name=base_model_name,
            test_size=test_size,
        )

        previous_metrics = dict(previous_metadata.get("best_metrics", {}))
        updated_history = list(previous_metadata.get("retrain_history") or [])
        updated_history.append(
            {
                "model_name": previous_metadata.get("model_name", model_name),
                "best_model_name": base_model_name,
                "saved_at": previous_metadata.get("saved_at"),
                "metrics": previous_metrics,
                "trained_rows": int(previous_metadata.get("trained_rows", 0)),
                "retrained_at": datetime.now(timezone.utc).isoformat(),
            }
        )

        enriched_result = dict(raw_result)
        enriched_result["previous_metrics"] = previous_metrics
        enriched_result["retrain_history"] = updated_history
        return enriched_result
