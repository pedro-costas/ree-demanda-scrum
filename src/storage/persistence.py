"""Capa de persistencia de modelos entrenados y metadatos (patrón Repository)."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

DEFAULT_MODELS_FOLDER: Path = Path("saved_models")
DEFAULT_TIME_STEP: str = "5 min"
DEFAULT_TARGET_VARIABLE: str = "Real"
_INVALID_NAME_PATTERN = re.compile(r"[^A-Za-z0-9_-]+")


def _to_json_serializable(value: Any) -> Any:
    """Convierte recursivamente valores a tipos nativos serializables en JSON.

    Normaliza colecciones, escalares de NumPy, fechas y rutas. Cualquier objeto
    no primitivo (como estimadores o transformadores dentro de un ``Pipeline``
    de scikit-learn) se convierte de forma segura a su representación textual
    con ``repr`` para evitar errores al ejecutar ``json.dump``.

    Args:
        value: Objeto o estructura anidada a normalizar.

    Returns:
        Any: Representación compatible con ``json.dump``.
    """
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, dict):
        return {str(k): _to_json_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_json_serializable(item) for item in value]
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item") and callable(value.item):
        try:
            return _to_json_serializable(value.item())
        except (TypeError, ValueError):
            pass
    if hasattr(value, "tolist") and callable(value.tolist):
        try:
            return _to_json_serializable(value.tolist())
        except (TypeError, ValueError):
            pass
    return repr(value)


def _extract_hyperparameters(model: Any) -> dict[str, Any]:
    """Extrae de forma segura los hiperparámetros de un modelo entrenado.

    Args:
        model: Objeto modelo (por ejemplo, estimador o ``Pipeline`` de
            scikit-learn).

    Returns:
        dict[str, Any]: Diccionario de hiperparámetros serializables en JSON,
        o diccionario vacío si el modelo no expone ``get_params()``.
    """
    if (
        model is None
        or not hasattr(model, "get_params")
        or not callable(model.get_params)
    ):
        return {}
    try:
        params = model.get_params()
    except Exception:
        return {}
    if isinstance(params, dict):
        return _to_json_serializable(params)
    return {}


class ModelRepository:
    """Repositorio de almacenamiento en disco para modelos y metadatos.

    Encapsula las operaciones CRUD de serialización (``.joblib``) y metadatos
    (``.json``) desacoplando al controlador y a la interfaz gráfica del sistema
    de archivos subyacente.

    Attributes:
        folder: Directorio base donde se almacenan los bundles de modelos.
    """

    def __init__(self, folder: str | Path = DEFAULT_MODELS_FOLDER) -> None:
        """Inicializa el repositorio indicando el directorio de persistencia.

        Args:
            folder: Ruta del directorio de modelos guardados. Por defecto
                ``Path("saved_models")``.
        """
        self.folder: Path = Path(folder)

    @staticmethod
    def sanitize_model_name(model_name: str) -> str:
        """Sanitiza el nombre del modelo para generar nombres de archivo seguros.

        Elimina rutas relativas, espacios y caracteres no alfanuméricos
        (conservando guiones y guiones bajos) para prevenir problemas de
        sistema de archivos o *path traversal*.

        Args:
            model_name: Nombre propuesto para el modelo.

        Returns:
            str: Identificador limpio y seguro para nombres de archivo.

        Raises:
            ValueError: Si el nombre queda vacío tras la sanitización.
        """
        if not isinstance(model_name, str):
            raise ValueError("El nombre del modelo debe ser una cadena de texto.")

        cleaned = _INVALID_NAME_PATTERN.sub("_", model_name.strip()).strip("_")
        if not cleaned:
            raise ValueError(
                "El nombre del modelo no es válido o quedó vacío tras sanitizarlo."
            )
        return cleaned

    def _get_bundle_paths(self, model_name: str) -> tuple[str, Path, Path]:
        """Obtiene el nombre sanitizado y las rutas ``.joblib`` y ``.json``.

        Args:
            model_name: Nombre del modelo (en bruto o ya sanitizado).

        Returns:
            tuple[str, Path, Path]: Tupla ``(safe_name, model_path, meta_path)``.
        """
        safe_name = self.sanitize_model_name(model_name)
        model_path = self.folder / f"{safe_name}.joblib"
        meta_path = self.folder / f"{safe_name}.json"
        return safe_name, model_path, meta_path

    def save(
        self,
        model: Any,
        metadata: dict[str, Any],
        model_name: str,
    ) -> str:
        """Guarda un modelo entrenado y sus metadatos asociados en el repositorio.

        Serializa el modelo con ``joblib.dump`` en ``<model_name>.joblib`` y
        escribe ``<model_name>.json`` con los campos estándar del contrato de
        persistencia, incluyendo ``time_step``, ``target_variable`` e
        ``hyperparameters`` (extraídos automáticamente desde ``get_params()``
        si no se proporcionan en ``metadata``).

        Args:
            model: Objeto modelo entrenado serializable con ``joblib``.
            metadata: Diccionario con metadatos del entrenamiento
                (``best_model_name``, ``best_metrics``, ``feature_columns``,
                ``trained_rows``, ``retrain_history``, etc.).
            model_name: Nombre lógico con el que guardar el modelo.

        Returns:
            str: Ruta al archivo ``.joblib`` generado.

        Raises:
            ValueError: Si ``model_name`` no es válido.
        """
        self.folder.mkdir(parents=True, exist_ok=True)
        safe_name, model_path, meta_path = self._get_bundle_paths(model_name)

        retrain_history = metadata.get("retrain_history")
        if retrain_history is None:
            retrain_history = []

        if "hyperparameters" in metadata and metadata["hyperparameters"] is not None:
            hyperparameters = _to_json_serializable(metadata["hyperparameters"])
        else:
            hyperparameters = _extract_hyperparameters(model)

        payload: dict[str, Any] = {
            "model_name": safe_name,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "best_model_name": str(metadata.get("best_model_name", "")),
            "best_metrics": _to_json_serializable(
                dict(metadata.get("best_metrics", {}))
            ),
            "feature_columns": [
                str(col) for col in metadata.get("feature_columns", [])
            ],
            "trained_rows": int(metadata.get("trained_rows", 0)),
            "time_step": str(metadata.get("time_step") or DEFAULT_TIME_STEP),
            "target_variable": str(
                metadata.get("target_variable") or DEFAULT_TARGET_VARIABLE
            ),
            "hyperparameters": hyperparameters,
            "retrain_history": _to_json_serializable(list(retrain_history)),
        }

        for key, value in metadata.items():
            if key not in payload:
                payload[str(key)] = _to_json_serializable(value)

        joblib.dump(model, model_path)
        with meta_path.open("w", encoding="utf-8") as meta_file:
            json.dump(payload, meta_file, indent=2, ensure_ascii=False)

        return str(model_path)

    def load(self, model_name: str) -> tuple[Any, dict[str, Any]]:
        """Carga un modelo entrenado y su diccionario de metadatos.

        Args:
            model_name: Nombre del modelo almacenado.

        Returns:
            tuple[Any, dict[str, Any]]: Tupla ``(model, metadata)``.

        Raises:
            FileNotFoundError: Si falta el archivo ``.joblib``, el archivo
                ``.json`` o ambos.
            ValueError: Si ``model_name`` no es válido.
        """
        safe_name, model_path, meta_path = self._get_bundle_paths(model_name)

        missing_files: list[str] = []
        if not model_path.is_file():
            missing_files.append(str(model_path))
        if not meta_path.is_file():
            missing_files.append(str(meta_path))

        if missing_files:
            raise FileNotFoundError(
                f"No se pudo cargar el modelo '{safe_name}'. "
                f"Faltan los siguientes archivos: {', '.join(missing_files)}."
            )

        model = joblib.load(model_path)
        with meta_path.open("r", encoding="utf-8") as meta_file:
            metadata: dict[str, Any] = json.load(meta_file)

        return model, metadata

    def list_models(self) -> list[dict[str, Any]]:
        """Lista los metadatos de todos los modelos guardados en el repositorio.

        Lee todos los archivos ``.json`` presentes en ``self.folder`` y los
        ordena cronológicamente de más reciente a más antiguo según
        ``saved_at``.

        Returns:
            list[dict[str, Any]]: Lista de diccionarios de metadatos ordenados
            por ``saved_at`` descendente.
        """
        if not self.folder.exists():
            return []

        models_metadata: list[dict[str, Any]] = []
        for meta_path in self.folder.glob("*.json"):
            with meta_path.open("r", encoding="utf-8") as meta_file:
                data = json.load(meta_file)
            if isinstance(data, dict):
                models_metadata.append(data)

        models_metadata.sort(
            key=lambda item: str(item.get("saved_at", "")),
            reverse=True,
        )
        return models_metadata

    def delete(self, model_name: str) -> bool:
        """Elimina del repositorio los archivos ``.joblib`` y ``.json`` de un modelo.

        Args:
            model_name: Nombre del modelo a eliminar.

        Returns:
            bool: ``True`` si se eliminó al menos uno de los archivos del
            bundle; ``False`` si ninguno existía.

        Raises:
            ValueError: Si ``model_name`` no es válido.
        """
        _, model_path, meta_path = self._get_bundle_paths(model_name)
        deleted = False

        for path in (model_path, meta_path):
            if path.is_file():
                path.unlink()
                deleted = True

        return deleted


def save_model_bundle(
    model: Any,
    metadata: dict[str, Any],
    model_name: str,
    folder: str | Path = DEFAULT_MODELS_FOLDER,
) -> str:
    """Guarda un modelo y sus metadatos delegando en ``ModelRepository``.

    Args:
        model: Objeto modelo entrenado serializable con ``joblib``.
        metadata: Metadatos del modelo y entrenamiento.
        model_name: Nombre del modelo a persistir.
        folder: Carpeta destino de almacenamiento. Por defecto ``saved_models``.

    Returns:
        str: Ruta al archivo ``.joblib`` guardado.
    """
    repo = ModelRepository(folder=folder)
    return repo.save(model=model, metadata=metadata, model_name=model_name)


def load_model_bundle(
    model_name: str,
    folder: str | Path = DEFAULT_MODELS_FOLDER,
) -> tuple[Any, dict[str, Any]]:
    """Carga un modelo y sus metadatos delegando en ``ModelRepository``.

    Args:
        model_name: Nombre del modelo a cargar.
        folder: Carpeta de almacenamiento. Por defecto ``saved_models``.

    Returns:
        tuple[Any, dict[str, Any]]: Tupla ``(model, metadata)``.
    """
    repo = ModelRepository(folder=folder)
    return repo.load(model_name=model_name)


def list_saved_models(
    folder: str | Path = DEFAULT_MODELS_FOLDER,
) -> list[dict[str, Any]]:
    """Lista los modelos guardados delegando en ``ModelRepository``.

    Args:
        folder: Carpeta de almacenamiento. Por defecto ``saved_models``.

    Returns:
        list[dict[str, Any]]: Lista de metadatos ordenada por ``saved_at``
        descendente.
    """
    repo = ModelRepository(folder=folder)
    return repo.list_models()


def delete_model_bundle(
    model_name: str,
    folder: str | Path = DEFAULT_MODELS_FOLDER,
) -> bool:
    """Elimina un modelo guardado delegando en ``ModelRepository``.

    Args:
        model_name: Nombre del modelo a eliminar.
        folder: Carpeta de almacenamiento. Por defecto ``saved_models``.

    Returns:
        bool: ``True`` si existía y se eliminó algún archivo; ``False`` en
        caso contrario.
    """
    repo = ModelRepository(folder=folder)
    return repo.delete(model_name=model_name)
