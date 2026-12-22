"""Entrenamiento, validación temporal, optimización y reentrenamiento de modelos."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Permite ejecutar tanto 'python src/models/trainer.py' como importarlo desde 'src.models.trainer'
try:
    from .features import build_features
except ImportError:
    from features import build_features

AVAILABLE_MODELS = [
    "LinearRegression",
    "Ridge",
    "RandomForest",
    "HistGradientBoosting",
]

# Rejilla compacta de hiperparámetros para optimizar HistGradientBoosting sin fuga de datos
HGB_PARAM_GRID = [
    {"learning_rate": 0.05, "max_iter": 200, "max_depth": 8, "min_samples_leaf": 20},
    {"learning_rate": 0.08, "max_iter": 250, "max_depth": 10, "min_samples_leaf": 20},
    {"learning_rate": 0.05, "max_iter": 300, "max_depth": None, "min_samples_leaf": 30},
]


def _compute_metrics(y_true, y_pred) -> dict[str, float]:
    """Calcula MAE, RMSE (en MW) y MAPE (en %)."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))

    non_zero = y_true_arr != 0
    if np.any(non_zero):
        mape = float(
            np.mean(np.abs((y_true_arr[non_zero] - y_pred_arr[non_zero]) / y_true_arr[non_zero]))
            * 100.0
        )
    else:
        mape = float("nan")

    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "MAPE": round(mape, 4),
    }


def _build_model(model_name: str, hgb_params: dict | None = None):
    """Instancia el modelo pedido por nombre."""
    if model_name == "LinearRegression":
        return LinearRegression()
    if model_name == "Ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if model_name == "RandomForest":
        return RandomForestRegressor(
            n_estimators=30,
            max_depth=14,
            min_samples_leaf=5,
            max_samples=0.5,
            n_jobs=-1,
            random_state=42,
        )
    if model_name == "HistGradientBoosting":
        params = hgb_params or {
            "learning_rate": 0.05,
            "max_iter": 250,
            "max_depth": 10,
            "min_samples_leaf": 20,
        }
        return HistGradientBoostingRegressor(**params, random_state=42)

    raise ValueError(
        f"Modelo no reconocido: '{model_name}'. "
        f"Opciones válidas: {AVAILABLE_MODELS}"
    )


def _optimize_hgb_params(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """Busca los mejores hiperparámetros para HistGradientBoosting usando solo X_train."""
    if len(X_train) < 1000:
        return HGB_PARAM_GRID[0]

    # División cronológica interna 85% / 15% para no tocar el conjunto de validación final
    inner_split = int(len(X_train) * 0.85)
    X_in_train, X_in_val = X_train.iloc[:inner_split], X_train.iloc[inner_split:]
    y_in_train, y_in_val = y_train.iloc[:inner_split], y_train.iloc[inner_split:]

    best_params = HGB_PARAM_GRID[0]
    best_mape = float("inf")

    for params in HGB_PARAM_GRID:
        candidate = HistGradientBoostingRegressor(**params, random_state=42)
        candidate.fit(X_in_train, y_in_train)
        preds = candidate.predict(X_in_val)
        metrics = _compute_metrics(y_in_val, preds)
        if metrics["MAPE"] < best_mape:
            best_mape = metrics["MAPE"]
            best_params = params

    return best_params


def _make_predictions_df(df_slice: pd.DataFrame, preds) -> pd.DataFrame:
    """Construye predictions_df respetando el contrato común."""
    out = df_slice[["Hora", "Real", "Prevista", "Programada"]].copy()
    out["Prediccion"] = np.asarray(preds, dtype=float)
    return out.reset_index(drop=True)


def _validate_split_params(df_len: int, test_size: float) -> int:
    """Valida test_size y devuelve el índice de corte cronológico."""
    if not (0.05 <= test_size <= 0.5):
        raise ValueError("test_size debe estar entre 0.05 y 0.5.")
    split_idx = int(df_len * (1.0 - test_size))
    if split_idx <= 0 or split_idx >= df_len:
        raise ValueError("test_size deja vacío el conjunto de entrenamiento o validación.")
    return split_idx


def train_and_optimize(
    df: pd.DataFrame,
    selected_models: list[str] | None = None,
    test_size: float = 0.2,
    use_rolling_window: bool = False,
) -> dict:
    """Entrena varios modelos con validación temporal y selecciona el óptimo.

    Args:
        df: DataFrame crudo con ['Hora', 'Real', 'Prevista', 'Programada'].
        selected_models: Lista de modelos a entrenar (por defecto todos los de AVAILABLE_MODELS).
        test_size: Proporción final reservada para validación (entre 0.05 y 0.5).
        use_rolling_window: Si True, usa validación de ventana móvil (TimeSeriesSplit, 3 particiones).

    Returns:
        Diccionario exacto del Contrato de Datos Común.
    """
    models_to_run = selected_models if selected_models else AVAILABLE_MODELS.copy()
    if not models_to_run:
        raise ValueError("selected_models no puede estar vacío.")

    df_feat, feature_columns = build_features(df)
    X = df_feat[feature_columns]
    y = df_feat["Real"]

    results_rows: list[dict] = []
    fitted_models: dict[str, object] = {}
    predictions_map: dict[str, pd.DataFrame] = {}

    if use_rolling_window:
        tscv = TimeSeriesSplit(n_splits=3)
        splits = list(tscv.split(X))
        best_hgb_params = (
            _optimize_hgb_params(X.iloc[splits[0][0]], y.iloc[splits[0][0]])
            if "HistGradientBoosting" in models_to_run
            else None
        )

        for name in models_to_run:
            fold_metrics = []
            last_model = None
            last_val_df = None
            last_preds = None

            for train_idx, val_idx in splits:
                model = _build_model(name, hgb_params=best_hgb_params)
                model.fit(X.iloc[train_idx], y.iloc[train_idx])
                preds = model.predict(X.iloc[val_idx])
                fold_metrics.append(_compute_metrics(y.iloc[val_idx], preds))
                last_model = model
                last_val_df = df_feat.iloc[val_idx]
                last_preds = preds

            avg_metrics = {
                "MAE": round(float(np.mean([m["MAE"] for m in fold_metrics])), 2),
                "RMSE": round(float(np.mean([m["RMSE"] for m in fold_metrics])), 2),
                "MAPE": round(float(np.mean([m["MAPE"] for m in fold_metrics])), 4),
            }
            results_rows.append({"Modelo": name, **avg_metrics})
            fitted_models[name] = last_model
            predictions_map[name] = _make_predictions_df(last_val_df, last_preds)
    else:
        split_idx = _validate_split_params(len(df_feat), test_size)
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]
        val_df = df_feat.iloc[split_idx:]

        best_hgb_params = (
            _optimize_hgb_params(X_train, y_train)
            if "HistGradientBoosting" in models_to_run
            else None
        )

        for name in models_to_run:
            model = _build_model(name, hgb_params=best_hgb_params)
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            metrics = _compute_metrics(y_val, preds)

            results_rows.append({"Modelo": name, **metrics})
            fitted_models[name] = model
            predictions_map[name] = _make_predictions_df(val_df, preds)

    comparison_table = (
        pd.DataFrame(results_rows, columns=["Modelo", "MAE", "RMSE", "MAPE"])
        .sort_values(by=["MAPE", "RMSE"], ascending=True)
        .reset_index(drop=True)
    )

    best_row = comparison_table.iloc[0]
    best_model_name = str(best_row["Modelo"])
    best_metrics = {
        "MAE": float(best_row["MAE"]),
        "RMSE": float(best_row["RMSE"]),
        "MAPE": float(best_row["MAPE"]),
    }

    return {
        "best_model_name": best_model_name,
        "best_model": fitted_models[best_model_name],
        "best_metrics": best_metrics,
        "comparison_table": comparison_table,
        "predictions_df": predictions_map[best_model_name],
        "feature_columns": feature_columns,
        "trained_rows": int(len(df_feat)),
    }


def retrain_model(
    existing_model,
    new_df: pd.DataFrame,
    model_name: str,
    test_size: float = 0.2,
) -> dict:
    """Reentrena un modelo existente con un nuevo dataset y devuelve sus nuevas métricas.

    Args:
        existing_model: Objeto modelo entrenado previamente (compatible con scikit-learn).
        new_df: Nuevo DataFrame crudo (p. ej. Dataset_Optimizacion_Demanda.csv).
        model_name: Nombre del algoritmo asociado al modelo.
        test_size: Proporción final reservada para evaluación temporal.

    Returns:
        Diccionario exacto del Contrato de Datos Común con el modelo reentrenado.
    """
    df_feat, feature_columns = build_features(new_df)
    split_idx = _validate_split_params(len(df_feat), test_size)

    X_train = df_feat[feature_columns].iloc[:split_idx]
    y_train = df_feat["Real"].iloc[:split_idx]
    X_val = df_feat[feature_columns].iloc[split_idx:]
    y_val = df_feat["Real"].iloc[split_idx:]
    val_df = df_feat.iloc[split_idx:]

    # Clona arquitectura e hiperparámetros del modelo previo; si falla, lo recrea por nombre
    if existing_model is not None and hasattr(existing_model, "fit") and hasattr(existing_model, "predict"):
        try:
            model = clone(existing_model)
        except Exception:
            model = _build_model(model_name)
    else:
        model = _build_model(model_name)

    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    metrics = _compute_metrics(y_val, preds)

    comparison_table = pd.DataFrame(
        [{"Modelo": model_name, **metrics}],
        columns=["Modelo", "MAE", "RMSE", "MAPE"],
    )

    return {
        "best_model_name": model_name,
        "best_model": model,
        "best_metrics": metrics,
        "comparison_table": comparison_table,
        "predictions_df": _make_predictions_df(val_df, preds),
        "feature_columns": feature_columns,
        "trained_rows": int(len(df_feat)),
    }


def predict_with_model(
    model,
    df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Genera predicciones sobre un DataFrame y devuelve columnas del contrato común."""
    if all(col in df.columns for col in feature_columns):
        df_feat = df.copy()
    else:
        df_feat, _ = build_features(df)

    missing = [col for col in feature_columns if col not in df_feat.columns]
    if missing:
        raise ValueError(f"Faltan columnas de features necesarias: {missing}")

    preds = model.predict(df_feat[feature_columns])
    return _make_predictions_df(df_feat, preds)


def _read_csv_fast(csv_path: Path) -> pd.DataFrame:
    """Detecta separador (';', ',' o tabulador) en la primera línea y lee el CSV rápido."""
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        header = f.readline()

    if header.count(";") > header.count(","):
        sep = ";"
    elif header.count("\t") > header.count(","):
        sep = "\t"
    else:
        sep = ","

    df = pd.read_csv(csv_path, sep=sep, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    return df


if __name__ == "__main__":
    import time

    project_root = Path(__file__).resolve().parents[2]
    data_dir = project_root / "data"
    init_csv = data_dir / "Dataset_Prevision_Demanda.csv"
    opt_csv = data_dir / "Dataset_Optimizacion_Demanda.csv"

    if not init_csv.exists():
        raise FileNotFoundError(f"No se encontró {init_csv}")

    print("=== 1. ENTRENAMIENTO INICIAL (Dataset_Prevision_Demanda.csv) ===")
    t0 = time.perf_counter()
    df_init = _read_csv_fast(init_csv)
    result = train_and_optimize(df_init)
    elapsed = time.perf_counter() - t0

    print(f"Tiempo total: {elapsed:.1f} s | Filas procesadas: {result['trained_rows']:,}")
    print("\nTabla comparativa (ordenada por menor MAPE):")
    print(result["comparison_table"].to_string(index=False))
    print(f"\nMejor modelo: {result['best_model_name']}")
    print(f"Métricas del mejor modelo: {result['best_metrics']}")

    # Referencia: error oficial de la columna 'Prevista' de REE en la misma ventana de validación
    pred_df = result["predictions_df"]
    valid_ref = pred_df.dropna(subset=["Real", "Prevista"])
    if not valid_ref.empty:
        ree_metrics = _compute_metrics(valid_ref["Real"], valid_ref["Prevista"])
        print(f"Referencia REE ('Prevista' oficial en validación): {ree_metrics}")

    print(f"\nClaves del contrato devueltas: {list(result.keys())}")
    print(f"Columnas de predictions_df: {list(pred_df.columns)}")

    if opt_csv.exists():
        print("\n=== 2. REENTRENAMIENTO (Dataset_Optimizacion_Demanda.csv) ===")
        t1 = time.perf_counter()
        df_opt = _read_csv_fast(opt_csv)
        retrain_res = retrain_model(
            existing_model=result["best_model"],
            new_df=df_opt,
            model_name=result["best_model_name"],
        )
        elapsed_re = time.perf_counter() - t1

        print(f"Tiempo total: {elapsed_re:.1f} s | Filas procesadas: {retrain_res['trained_rows']:,}")
        print(f"Modelo reentrenado: {retrain_res['best_model_name']}")
        print(f"Nuevas métricas tras reentrenar: {retrain_res['best_metrics']}")

        opt_pred = retrain_res["predictions_df"]
        valid_opt_ref = opt_pred.dropna(subset=["Real", "Prevista"])
        if not valid_opt_ref.empty:
            ree_opt_metrics = _compute_metrics(valid_opt_ref["Real"], valid_opt_ref["Prevista"])
            print(f"Referencia REE ('Prevista' oficial en validación): {ree_opt_metrics}")
    else:
        print(f"\n(Aviso: no se encontró {opt_csv}; se omitió la prueba de reentrenamiento).")