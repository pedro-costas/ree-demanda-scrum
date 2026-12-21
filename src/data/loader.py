"""Módulo de carga, validación y resumen de datasets de demanda eléctrica (REE)."""

from __future__ import annotations

from pathlib import Path
from typing import IO, Any

import pandas as pd

REQUIRED_COLUMNS: list[str] = ["Hora", "Real", "Prevista", "Programada"]
NUMERIC_COLUMNS: tuple[str, ...] = ("Real", "Prevista", "Programada")


def load_demand_csv(file_or_path: str | Path | IO[Any]) -> pd.DataFrame:
    """Carga y valida un archivo CSV de demanda eléctrica de REE.

    Acepta tanto una ruta en disco como un objeto file-like en memoria
    (por ejemplo, ``UploadedFile`` de Streamlit o ``io.StringIO``). Valida la
    presencia de las columnas obligatorias, convierte ``Hora`` a ``datetime``,
    valida el tipo numérico de las columnas de demanda, ordena cronológicamente
    y elimina registros con marca temporal duplicada.

    Args:
        file_or_path: Ruta al archivo CSV (``str`` o ``Path``) o flujo de
            lectura en memoria compatible con ``pandas.read_csv``.

    Returns:
        pd.DataFrame: DataFrame limpio, ordenado cronológicamente por ``Hora``,
        sin marcas temporales duplicadas y con índice reiniciado.

    Raises:
        FileNotFoundError: Si ``file_or_path`` es una ruta que no existe.
        ValueError: Si faltan columnas obligatorias, el archivo está vacío,
            existen fechas inválidas en ``Hora`` o valores no numéricos en las
            columnas de demanda.
    """
    if isinstance(file_or_path, (str, Path)):
        path = Path(file_or_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"No se encontró el archivo CSV en la ruta especificada: {path}"
            )
        df = pd.read_csv(path)
    else:
        if hasattr(file_or_path, "seek"):
            file_or_path.seek(0)
        df = pd.read_csv(file_or_path)

    df.columns = [str(col).lstrip("\ufeff").strip() for col in df.columns]

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Faltan columnas obligatorias en el CSV: {missing_columns}. "
            f"Columnas requeridas: {REQUIRED_COLUMNS}."
        )

    if df.empty:
        raise ValueError("El archivo CSV está vacío y no contiene registros.")

    parsed_hora = pd.to_datetime(df["Hora"], errors="coerce")
    invalid_dates = int(parsed_hora.isna().sum())
    if invalid_dates > 0:
        raise ValueError(
            f"La columna 'Hora' contiene {invalid_dates} valores inválidos o nulos "
            "que no pueden convertirse a datetime."
        )
    df["Hora"] = parsed_hora

    for col in NUMERIC_COLUMNS:
        non_null_mask = df[col].notna()
        numeric_series = pd.to_numeric(df[col], errors="coerce")
        invalid_numeric = int((non_null_mask & numeric_series.isna()).sum())
        if invalid_numeric > 0:
            raise ValueError(
                f"La columna '{col}' contiene {invalid_numeric} valores no numéricos."
            )
        df[col] = numeric_series

    df = (
        df.sort_values(by="Hora", ascending=True, kind="mergesort")
        .drop_duplicates(subset=["Hora"], keep="last")
        .reset_index(drop=True)
    )
    return df


def get_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Calcula un resumen estadístico y temporal de un dataset de demanda.

    Args:
        df: DataFrame de demanda previamente validado con las columnas
            obligatorias definidas en ``REQUIRED_COLUMNS``.

    Returns:
        dict[str, Any]: Diccionario con las claves ``rows``, ``start_date``,
        ``end_date``, ``null_counts``, ``real_mean``, ``real_min``,
        ``real_max`` y ``real_std``.

    Raises:
        ValueError: Si al DataFrame le falta alguna columna obligatoria.
    """
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"El DataFrame no contiene las columnas obligatorias: {missing_columns}."
        )

    rows = int(len(df))
    null_counts = {str(col): int(count) for col, count in df.isna().sum().items()}

    if rows == 0:
        return {
            "rows": 0,
            "start_date": None,
            "end_date": None,
            "null_counts": null_counts,
            "real_mean": None,
            "real_min": None,
            "real_max": None,
            "real_std": None,
        }

    real_series = df["Real"]
    return {
        "rows": rows,
        "start_date": df["Hora"].min(),
        "end_date": df["Hora"].max(),
        "null_counts": null_counts,
        "real_mean": float(real_series.mean()),
        "real_min": float(real_series.min()),
        "real_max": float(real_series.max()),
        "real_std": float(real_series.std()),
    }
