import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="REE - Predicción de Demanda Eléctrica",
    layout="wide",
)

try:
    from src.controller import AppController

    controller = AppController()
    MOCK_MODE = False
except Exception:
    controller = None
    MOCK_MODE = True


def mock_train_and_optimize(
    df: pd.DataFrame,
    selected_models: list[str],
    test_size: float,
    use_rolling_window: bool,
) -> dict:
    tail = df.tail(min(2000, len(df))).copy()
    rng = np.random.default_rng(42)
    tail["Prediccion"] = tail["Real"] * (1 + rng.normal(0, 0.006, len(tail)))

    models = selected_models or ["HistGradientBoosting", "LinearRegression"]
    rows = []
    for idx, name in enumerate(models):
        mape = round(0.65 + idx * 0.35 + (0.05 if use_rolling_window else 0.0), 2)
        rows.append({
            "Modelo": name,
            "MAE": round(150.0 + idx * 75.0, 1),
            "RMSE": round(215.0 + idx * 95.0, 1),
            "MAPE": mape,
        })
    comp = pd.DataFrame(rows).sort_values("MAPE").reset_index(drop=True)
    best_name = str(comp.loc[0, "Modelo"])
    best_metrics = {
        "MAE": float(comp.loc[0, "MAE"]),
        "RMSE": float(comp.loc[0, "RMSE"]),
        "MAPE": float(comp.loc[0, "MAPE"]),
    }
    return {
        "best_model_name": best_name,
        "best_model": f"mock_{best_name}",
        "best_metrics": best_metrics,
        "comparison_table": comp,
        "predictions_df": tail[["Hora", "Real", "Prevista", "Programada", "Prediccion"]],
        "feature_columns": ["lag_1", "lag_12", "lag_288", "rolling_mean_12"],
        "trained_rows": int(len(df) * (1 - test_size)),
    }


def plot_series(df: pd.DataFrame, cols: list[str], title: str) -> go.Figure:
    fig = go.Figure()
    for col in cols:
        if col in df.columns:
            fig.add_trace(go.Scatter(x=df["Hora"], y=df[col], mode="lines", name=col))
    fig.update_layout(title=title, xaxis_title="Hora", yaxis_title="MW", hovermode="x unified")
    return fig


st.title("Sistema de Predicción de Demanda Eléctrica (REE)")
st.caption("Entrenamiento, visualización, guardado y reentrenamiento de series temporales")

if MOCK_MODE:
    st.warning("Modo simulado activo (sin conectar aún a src/controller.py).")

st.session_state.setdefault("saved_models_mock", {})
st.session_state.setdefault("train_result", None)
st.session_state.setdefault("retrain_result", None)

tab1, tab2, tab3 = st.tabs([
    "1. Datos y Exploración",
    "2. Entrenamiento y Modelo Optimizado",
    "3. Gestión y Reentrenamiento de Modelos",
])

with tab1:
    st.subheader("Carga y exploración de CSV")
    uploaded = st.file_uploader("Sube un dataset de demanda (.csv)", type=["csv"], key="csv_tab1")
    use_default = st.checkbox("Usar data/Dataset_Prevision_Demanda.csv si existe")

    df = None
    if uploaded is not None:
        df = pd.read_csv(uploaded)
    elif use_default:
        try:
            df = pd.read_csv("data/Dataset_Prevision_Demanda.csv")
        except Exception as exc:
            st.error(f"No se pudo abrir el CSV por defecto: {exc}")

    if df is not None:
        required = {"Hora", "Real", "Prevista", "Programada"}
        if not required.issubset(df.columns):
            st.error(f"Faltan columnas obligatorias: {sorted(required - set(df.columns))}")
        else:
            df["Hora"] = pd.to_datetime(df["Hora"])
            df = df.sort_values("Hora").reset_index(drop=True)
            st.session_state["df"] = df

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Registros", f"{len(df):,}")
            c2.metric("Inicio", str(df["Hora"].min().date()))
            c3.metric("Fin", str(df["Hora"].max().date()))
            c4.metric("Demanda Media (MW)", f"{df['Real'].mean():,.0f}")

            default_start = max(df["Hora"].min().date(), (df["Hora"].max() - pd.Timedelta(days=14)).date())
            date_range = st.date_input(
                "Rango de fechas para la gráfica",
                value=(default_start, df["Hora"].max().date()),
                min_value=df["Hora"].min().date(),
                max_value=df["Hora"].max().date(),
            )
            if isinstance(date_range, tuple) and len(date_range) == 2:
                start_dt = pd.to_datetime(date_range[0])
                end_dt = pd.to_datetime(date_range[1]) + pd.Timedelta(days=1)
                view_df = df[(df["Hora"] >= start_dt) & (df["Hora"] < end_dt)]
            else:
                view_df = df.tail(2016)

            st.plotly_chart(
                plot_series(view_df, ["Real", "Prevista", "Programada"], "Demanda Real vs Prevista vs Programada"),
                use_container_width=True,
            )
            st.dataframe(view_df.head(100), use_container_width=True)

with tab2:
    st.subheader("Entrenar, validar y obtener modelo optimizado")
    df_train = st.session_state.get("df")
    if df_train is None:
        st.info("Carga primero un CSV en la pestaña 1.")
    else:
        selected_models = st.multiselect(
            "Modelos a entrenar",
            ["LinearRegression", "HistGradientBoosting", "RandomForest", "HoltWinters"],
            default=["LinearRegression", "HistGradientBoosting", "HoltWinters"],
        )
        col_a, col_b = st.columns(2)
        test_size = col_a.slider("Proporción de validación temporal", 0.1, 0.3, 0.2, 0.05)
        use_rolling = col_b.checkbox("Usar validación por ventana móvil", value=True)

        if st.button("Entrenar y optimizar modelos", type="primary"):
            if MOCK_MODE or not hasattr(controller, "entrenar_y_optimizar"):
                res = mock_train_and_optimize(df_train, selected_models, test_size, use_rolling)
            else:
                res = controller.entrenar_y_optimizar(df_train, selected_models, test_size, use_rolling)
            st.session_state["train_result"] = res

        res = st.session_state.get("train_result")
        if res is not None:
            metrics = res["best_metrics"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Modelo optimizado", res["best_model_name"])
            m2.metric("MAE (MW)", f"{metrics['MAE']:.2f}")
            m3.metric("RMSE (MW)", f"{metrics['RMSE']:.2f}")
            m4.metric("MAPE (%)", f"{metrics['MAPE']:.2f}%")

            if metrics["MAPE"] <= 2.0:
                st.success("Cumple el objetivo de precisión de REE (MAPE <= 1,5% - 2%).")
            else:
                st.warning("MAPE por encima del objetivo de REE (1,5% - 2%).")

            st.dataframe(res["comparison_table"], use_container_width=True)
            pred_df = res["predictions_df"].copy()
            pred_df["Hora"] = pd.to_datetime(pred_df["Hora"])
            st.plotly_chart(
                plot_series(pred_df.tail(2016), ["Real", "Prediccion", "Prevista"], "Real vs Predicción"),
                use_container_width=True,
            )

            model_name = st.text_input("Nombre para guardar el modelo", value=f"{res['best_model_name']}_v1")
            if st.button("Guardar modelo optimizado"):
                if not MOCK_MODE and hasattr(controller, "guardar_modelo"):
                    controller.guardar_modelo(res["best_model"], res, model_name)
                else:
                    st.session_state["saved_models_mock"][model_name] = res
                st.success(f"Modelo guardado como '{model_name}'.")

with tab3:
    st.subheader("Cargar modelos guardados y reentrenar con nuevos datos")
    if not MOCK_MODE and hasattr(controller, "listar_modelos"):
        models_list = controller.listar_modelos()
        model_names = [m["name"] if isinstance(m, dict) else str(m) for m in models_list]
    else:
        model_names = list(st.session_state["saved_models_mock"].keys())

    if not model_names:
        st.info("Aún no hay modelos guardados. Entrena y guarda uno en la pestaña 2.")
    else:
        chosen = st.selectbox("Modelos disponibles", model_names)
        if st.button("Cargar modelo"):
            if not MOCK_MODE and hasattr(controller, "cargar_modelo"):
                loaded = controller.cargar_modelo(chosen)
                st.session_state["loaded_model"] = loaded
            else:
                st.session_state["loaded_model"] = st.session_state["saved_models_mock"][chosen]
            st.success(f"Modelo '{chosen}' cargado.")

        uploaded_new = st.file_uploader("Sube CSV de reentrenamiento (ej. Dataset_Optimizacion_Demanda.csv)", type=["csv"], key="csv_tab3")
        if st.button("Reentrenar modelo") and uploaded_new is not None:
            new_df = pd.read_csv(uploaded_new)
            new_df["Hora"] = pd.to_datetime(new_df["Hora"])
            prev = st.session_state.get("loaded_model") or st.session_state.get("train_result")
            if not MOCK_MODE and hasattr(controller, "reentrenar_modelo"):
                new_res = controller.reentrenar_modelo(chosen, new_df)
            else:
                new_res = mock_train_and_optimize(new_df, [chosen.split("_")[0]], 0.2, True)
            st.session_state["retrain_result"] = {"before": prev, "after": new_res}

        rt = st.session_state.get("retrain_result")
        if rt is not None:
            before_m = (rt["before"] or {}).get("best_metrics", {})
            after_m = rt["after"]["best_metrics"]
            comp_df = pd.DataFrame([
                {"Estado": "Antes", **before_m},
                {"Estado": "Después", **after_m},
            ])
            st.dataframe(comp_df, use_container_width=True)
