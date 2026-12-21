"""Ingeniería de características temporales para predicción de demanda eléctrica."""

from pathlib import Path
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["Hora", "Real", "Prevista", "Programada"]

# Frecuencia de muestreo: 1 registro cada 5 minutos
# 12 registros = 1 hora | 288 registros = 24 horas | 2016 registros = 7 días
LAG_STEPS = [1, 12, 288, 2016]
ROLLING_WINDOWS = [12, 288]

FEATURE_COLUMNS = [
    "step",
    "hour",
    "minute",
    "dayofweek",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "lag_1",
    "lag_12",
    "lag_288",
    "lag_2016",
    "rolling_mean_12",
    "rolling_mean_288",
]


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Transforma la serie temporal cruda en un DataFrame con variables predictoras.

    Genera variables de paso temporal y calendario, retardos (lags) de la serie
    'Real' y medias móviles desplazadas (shift(1)) para evitar fuga de datos futuros.
    No incluye 'Prevista' ni 'Programada' como features para competir limpiamente
    contra la previsión oficial de REE.

    Args:
        df: DataFrame con al menos las columnas ['Hora', 'Real', 'Prevista', 'Programada'].

    Returns:
        Tupla (df_con_features, lista_de_columnas_feature).
    """
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Faltan columnas obligatorias en el DataFrame: {missing}. "
            f"Columnas recibidas: {list(df.columns)}"
        )

    out = df.copy()

    # Limpieza básica y orden cronológico estricto
    out["Hora"] = pd.to_datetime(out["Hora"], errors="coerce")
    for col in ["Real", "Prevista", "Programada"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = (
        out.dropna(subset=["Hora", "Real"])
        .sort_values("Hora")
        .drop_duplicates(subset=["Hora"])
        .reset_index(drop=True)
    )

    # 1. Características de paso temporal y calendario
    out["step"] = np.arange(len(out), dtype=int)
    out["hour"] = out["Hora"].dt.hour
    out["minute"] = out["Hora"].dt.minute
    out["dayofweek"] = out["Hora"].dt.dayofweek
    out["month"] = out["Hora"].dt.month
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)

    # Codificación cíclica continua de la hora (evita salto brusco entre 23:55 y 00:00)
    hour_decimal = out["hour"] + out["minute"] / 60.0
    out["hour_sin"] = np.sin(2 * np.pi * hour_decimal / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour_decimal / 24.0)

    # 2. Características de retardo (lags) sobre 'Real'
    for lag in LAG_STEPS:
        out[f"lag_{lag}"] = out["Real"].shift(lag)

    # 3. Medias móviles sobre valores estrictamente pasados (shift(1) evita fuga de datos)
    past_real = out["Real"].shift(1)
    for window in ROLLING_WINDOWS:
        out[f"rolling_mean_{window}"] = past_real.rolling(window=window).mean()

    # Eliminar las primeras filas sin historial suficiente (las 2016 iniciales = 1 semana)
    out = out.dropna(subset=FEATURE_COLUMNS + ["Real"]).reset_index(drop=True)

    if out.empty:
        raise ValueError(
            "El DataFrame no tiene suficientes registros válidos para generar "
            f"los retardos requeridos (se necesitan más de {max(LAG_STEPS)} filas)."
        )

    return out, FEATURE_COLUMNS.copy()


if __name__ == "__main__":
    # Prueba independiente rápida usando el CSV real en la carpeta data/
    project_root = Path(__file__).resolve().parents[2]
    csv_path = project_root / "data" / "Dataset_Prevision_Demanda.csv"

    if not csv_path.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo en {csv_path}. "
            "Asegúrate de haberlo copiado dentro de la carpeta data/."
        )

    # Lectura robusta por si el CSV usa ';' o ',' como separador
    sample_df = pd.read_csv(csv_path, sep=None, engine="python", encoding="utf-8-sig")
    sample_df.columns = [c.strip() for c in sample_df.columns]

    print(f"Columnas detectadas en el CSV: {list(sample_df.columns)}")
    print(f"Filas originales: {len(sample_df):,}")

    df_feat, features = build_features(sample_df)

    print(f"Filas tras generar features: {len(df_feat):,}")
    print(f"Total features ({len(features)}): {features}")
    print(f"Nulos en features: {int(df_feat[features].isna().sum().sum())}")
    print(f"Rango temporal final: {df_feat['Hora'].min()} -> {df_feat['Hora'].max()}")
    print("\nPrimeras 3 filas de columnas clave:")
    print(df_feat[["Hora", "Real"] + features[:5]].head(3).to_string(index=False))