"""Interfaz gráfica Streamlit para el sistema de predicción de demanda REE."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Asegura que la raíz del repositorio esté en sys.path al ejecutar
# `streamlit run src/ui/app.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.controller import AppController  # noqa: E402

MIN_ROWS_FOR_PREDICTION = 2017
MAX_PLOT_POINTS = 25000

st.set_page_config(
    page_title="REE - Predicción de Demanda Eléctrica",
    layout="wide",
)

controller = AppController()


def plot_series(df: pd.DataFrame, cols: list[str], title: str) -> go.Figure:
    """Genera una gráfica interactiva de series temporales optimizada con WebGL."""
    plot_df = df
    if len(plot_df) > MAX_PLOT_POINTS:
        step = max(1, len(plot_df) // MAX_PLOT_POINTS)
        plot_df = plot_df.iloc[::step]

    fig = go.Figure()
    for col in cols:
        if col in plot_df.columns:
            fig.add_trace(
                go.Scattergl(
                    x=plot_df["Hora"],
                    y=plot_df[col],
                    mode="lines",
                    name=col,
                )
            )
    fig.update_layout(
        title=title,
        xaxis_title="Hora",
        yaxis_title="MW",
        hovermode="x unified",
    )
    return fig


def render_model_metadata(meta: dict) -> None:
    """Muestra la descripción, métricas e hiperparámetros de un modelo guardado."""
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Algoritmo", str(meta.get("best_model_name", "N/D")))
    d2.metric("Paso temporal", str(meta.get("time_step", "5 min")))
    d3.metric("Variable objetivo", str(meta.get("target_variable", "Real")))
    d4.metric("Filas entrenadas", f"{int(meta.get('trained_rows', 0)):,}")

    metrics = meta.get("best_metrics") or {}
    if metrics:
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE (MW)", f"{float(metrics.get('MAE', 0.0)):.2f}")
        m2.metric("RMSE (MW)", f"{float(metrics.get('RMSE', 0.0)):.2f}")
        m3.metric("MAPE (%)", f"{float(metrics.get('MAPE', 0.0)):.4f}%")

    saved_at = meta.get("saved_at")
    if saved_at:
        st.caption(f"Guardado en: `{saved_at}`")

    with st.expander("Hiperparámetros y configuración guardada (JSON)", expanded=False):
        st.json(meta.get("hyperparameters", {}))
        features = meta.get("feature_columns", [])
        if features:
            st.caption(f"Features ({len(features)}): {', '.join(features)}")
        history = meta.get("retrain_history") or []
        if history:
            st.markdown("**Historial de reentrenamientos:**")
            st.json(history)


st.title("Sistema de Predicción de Demanda Eléctrica (REE)")
st.caption("Entrenamiento, visualización, guardado y reentrenamiento de series temporales")

st.session_state.setdefault("df", None)
st.session_state.setdefault("df_summary", None)
st.session_state.setdefault("train_result", None)
st.session_state.setdefault("loaded_model_name", None)
st.session_state.setdefault("loaded_model", None)
st.session_state.setdefault("loaded_metadata", None)
st.session_state.setdefault("pred_result", None)
st.session_state.setdefault("retrain_result", None)

tab1, tab2, tab3 = st.tabs([
    "1. Datos y Exploración",
    "2. Entrenamiento y Modelo Optimizado",
    "3. Gestión y Reentrenamiento de Modelos",
])

with tab1:
    st.subheader("Carga y exploración de CSV")
    uploaded = st.file_uploader(
        "Sube un dataset de demanda (.csv)",
        type=["csv"],
        key="csv_tab1",
    )
    use_default = st.checkbox(
        "Usar data/Dataset_Prevision_Demanda.csv si existe",
        key="use_default_tab1",
    )

    df = None
    summary = None
    if uploaded is not None:
        try:
            df, summary = controller.cargar_datos(uploaded)
        except Exception as exc:
            st.error(f"Error al cargar el CSV subido: {exc}")
    elif use_default:
        try:
            df, summary = controller.cargar_datos(
                PROJECT_ROOT / "data" / "Dataset_Prevision_Demanda.csv"
            )
        except Exception as exc:
            st.error(f"No se pudo abrir el CSV por defecto: {exc}")

    if df is not None and summary is not None:
        st.session_state["df"] = df
        st.session_state["df_summary"] = summary

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Registros", f"{summary['rows']:,}")
        c2.metric("Inicio", str(summary["start_date"].date()))
        c3.metric("Fin", str(summary["end_date"].date()))
        c4.metric("Demanda Media (MW)", f"{summary['real_mean']:,.0f}")

        default_start = max(
            df["Hora"].min().date(),
            (df["Hora"].max() - pd.Timedelta(days=14)).date(),
        )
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

        if len(view_df) > MAX_PLOT_POINTS:
            st.info(
                f"El rango seleccionado tiene {len(view_df):,} puntos; "
                "se muestra una vista submuestreada para mantener la fluidez."
            )

        st.plotly_chart(
            plot_series(
                view_df,
                ["Real", "Prevista", "Programada"],
                "Demanda Real vs Prevista vs Programada",
            ),
            width="stretch",
        )
        st.dataframe(view_df.head(100), width="stretch")

with tab2:
    st.subheader("Entrenar, validar y obtener modelo optimizado")
    df_train = st.session_state.get("df")
    if df_train is None:
        st.info("Carga primero un CSV en la pestaña 1.")
    else:
        available_models = controller.obtener_modelos_disponibles()
        selected_models = st.multiselect(
            "Modelos a entrenar",
            available_models,
            default=available_models,
        )
        col_a, col_b = st.columns(2)
        test_size = col_a.slider(
            "Proporción de validación temporal",
            0.1,
            0.3,
            0.2,
            0.05,
        )
        use_rolling = col_b.checkbox(
            "Usar validación por ventana móvil",
            value=False,
        )

        if st.button("Entrenar y optimizar modelos", type="primary"):
            if not selected_models:
                st.warning("Selecciona al menos un modelo para entrenar.")
            else:
                try:
                    with st.spinner("Entrenando y optimizando modelos..."):
                        res = controller.entrenar_y_optimizar(
                            df_train,
                            selected_models=selected_models,
                            test_size=test_size,
                            use_rolling_window=use_rolling,
                        )
                    st.session_state["train_result"] = res
                except Exception as exc:
                    st.error(f"Error durante el entrenamiento: {exc}")

        res = st.session_state.get("train_result")
        if res is not None:
            metrics = res["best_metrics"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Modelo optimizado", res["best_model_name"])
            m2.metric("MAE (MW)", f"{metrics['MAE']:.2f}")
            m3.metric("RMSE (MW)", f"{metrics['RMSE']:.2f}")
            m4.metric("MAPE (%)", f"{metrics['MAPE']:.4f}%")

            if metrics["MAPE"] <= 2.0:
                st.success("Cumple el objetivo de precisión de REE (MAPE <= 1,5% - 2%).")
            else:
                st.warning("MAPE por encima del objetivo de REE (1,5% - 2%).")

            st.caption(
                f"Paso temporal: 5 min | Variable objetivo: Real | "
                f"Filas procesadas: {res['trained_rows']:,}"
            )
            best_model_obj = res.get("best_model")
            if hasattr(best_model_obj, "get_params"):
                with st.expander("Hiperparámetros del modelo ganador", expanded=False):
                    safe_params = {
                        k: (
                            v
                            if type(v) in (bool, int, float, str) or v is None
                            else repr(v)
                        )
                        for k, v in best_model_obj.get_params().items()
                    }
                    st.json(safe_params)

            st.dataframe(res["comparison_table"], width="stretch")
            pred_df = res["predictions_df"].copy()
            pred_df["Hora"] = pd.to_datetime(pred_df["Hora"])
            st.plotly_chart(
                plot_series(
                    pred_df.tail(2016),
                    ["Real", "Prediccion", "Prevista"],
                    "Real vs Predicción (últimos 7 días de validación)",
                ),
                width="stretch",
            )

            model_name = st.text_input(
                "Nombre para guardar el modelo",
                value=f"{res['best_model_name']}_v1",
            )
            if st.button("Guardar modelo optimizado"):
                try:
                    saved_path = controller.guardar_modelo(res, model_name)
                    st.success(f"Modelo guardado como '{model_name}' ({saved_path}).")
                except Exception as exc:
                    st.error(f"No se pudo guardar el modelo: {exc}")

with tab3:
    st.subheader("Cargar modelos guardados, predecir y reentrenar con nuevos datos")
    models_list = controller.listar_modelos()
    models_by_name = {
        str(m["model_name"]): m
        for m in models_list
        if isinstance(m, dict) and "model_name" in m
    }
    model_names = list(models_by_name.keys())

    if not model_names:
        st.info("Aún no hay modelos guardados. Entrena y guarda uno en la pestaña 2.")
    else:
        chosen = st.selectbox("Modelos disponibles", model_names)
        selected_meta = models_by_name[chosen]

        st.markdown("#### Descripción, métricas e hiperparámetros del modelo")
        render_model_metadata(selected_meta)

        if st.button("Cargar modelo"):
            try:
                loaded_model, loaded_meta = controller.cargar_modelo(chosen)
                st.session_state["loaded_model_name"] = chosen
                st.session_state["loaded_model"] = loaded_model
                st.session_state["loaded_metadata"] = loaded_meta
                st.success(f"Modelo '{chosen}' cargado correctamente desde disco.")
            except Exception as exc:
                st.error(f"Error al cargar el modelo '{chosen}': {exc}")

        st.divider()
        st.markdown("#### Predecir con el modelo seleccionado")
        uploaded_pred = st.file_uploader(
            "Sube un CSV para predecir (opcional; si no, se usará el dataset cargado en la pestaña 1)",
            type=["csv"],
            key="csv_pred_tab3",
        )
        if st.button("Ejecutar predicción"):
            pred_input_df = None
            if uploaded_pred is not None:
                try:
                    pred_input_df, _ = controller.cargar_datos(uploaded_pred)
                except Exception as exc:
                    st.error(f"Error al leer el CSV para predicción: {exc}")
            else:
                pred_input_df = st.session_state.get("df")

            if pred_input_df is None:
                st.warning(
                    "Sube un CSV aquí o carga primero un dataset en la pestaña 1."
                )
            elif len(pred_input_df) < MIN_ROWS_FOR_PREDICTION:
                st.error(
                    f"El dataset tiene {len(pred_input_df):,} filas, pero se necesitan "
                    f"al menos {MIN_ROWS_FOR_PREDICTION:,} filas (> 7 días a 5 min) "
                    "para calcular los retardos temporales (lag_2016)."
                )
            else:
                try:
                    with st.spinner("Generando predicciones..."):
                        pred_out = controller.predecir_con_modelo(chosen, pred_input_df)
                    st.session_state["pred_result"] = pred_out
                except ValueError as exc:
                    st.error(f"No se pudo generar la predicción: {exc}")
                except Exception as exc:
                    st.error(f"Error inesperado al predecir: {exc}")

        pred_result = st.session_state.get("pred_result")
        if pred_result is not None:
            st.plotly_chart(
                plot_series(
                    pred_result.tail(2016),
                    ["Real", "Prediccion", "Prevista"],
                    f"Predicción del modelo '{chosen}' (últimos 7 días)",
                ),
                width="stretch",
            )
            st.dataframe(pred_result.tail(100), width="stretch")

        st.divider()
        st.markdown("#### Reentrenar modelo con nuevos datos")
        uploaded_new = st.file_uploader(
            "Sube CSV de reentrenamiento (ej. Dataset_Optimizacion_Demanda.csv)",
            type=["csv"],
            key="csv_tab3",
        )
        use_default_opt = st.checkbox(
            "Usar data/Dataset_Optimizacion_Demanda.csv si existe",
            key="use_default_opt_tab3",
        )

        if st.button("Reentrenar modelo", type="primary"):
            new_df = None
            if uploaded_new is not None:
                try:
                    new_df, _ = controller.cargar_datos(uploaded_new)
                except Exception as exc:
                    st.error(f"Error al leer el CSV de reentrenamiento: {exc}")
            elif use_default_opt:
                try:
                    new_df, _ = controller.cargar_datos(
                        PROJECT_ROOT / "data" / "Dataset_Optimizacion_Demanda.csv"
                    )
                except Exception as exc:
                    st.error(f"No se pudo abrir Dataset_Optimizacion_Demanda.csv: {exc}")
            else:
                st.warning(
                    "Sube un CSV de reentrenamiento o marca la opción de usar "
                    "Dataset_Optimizacion_Demanda.csv."
                )

            if new_df is not None:
                try:
                    with st.spinner(f"Reentrenando '{chosen}'..."):
                        new_res = controller.reentrenar_modelo(chosen, new_df)
                    st.session_state["retrain_result"] = {
                        "source_model": chosen,
                        "before": new_res.get("previous_metrics", {}),
                        "after": new_res,
                    }
                except Exception as exc:
                    st.error(f"Error durante el reentrenamiento: {exc}")

        rt = st.session_state.get("retrain_result")
        if rt is not None:
            before_m = rt.get("before") or {}
            after_res = rt["after"]
            after_m = after_res["best_metrics"]
            comp_df = pd.DataFrame([
                {"Estado": "Antes", **before_m},
                {"Estado": "Después", **after_m},
            ])
            st.dataframe(comp_df, width="stretch")

            save_retrained_name = st.text_input(
                "Nombre para guardar el modelo reentrenado",
                value=f"{rt['source_model']}_retrained",
                key="retrain_save_name",
            )
            if st.button("Guardar modelo reentrenado"):
                try:
                    saved_path = controller.guardar_modelo(
                        after_res,
                        save_retrained_name,
                    )
                    st.success(
                        f"Modelo reentrenado guardado como '{save_retrained_name}' "
                        f"({saved_path})."
                    )
                except Exception as exc:
                    st.error(f"No se pudo guardar el modelo reentrenado: {exc}")
