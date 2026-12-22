# Predicción de Demanda Eléctrica REE — MLSoft

Aplicación desarrollada en **Python** y **Streamlit** para el análisis, entrenamiento, optimización, persistencia y reentrenamiento de modelos de predicción de demanda eléctrica sobre series temporales de Red Eléctrica de España (REE) con frecuencia de 5 minutos (objetivo de error **MAPE < 1,5%–2%**).

---

## 1. Guía de instalación y despliegue

### Requisitos previos
- **Python 3.10 o superior** (recomendado 3.11+ / 3.13).
- **Git** instalado y accesible desde la terminal.
- Conexión a internet para descargar las dependencias de Python.

### 1.1. Clonar el repositorio
```bash
git clone https://github.com/pedro-costas/ree-demanda-scrum.git
cd ree-demanda-scrum
```

### 1.2. Crear y activar el entorno virtual (`.venv`)

#### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
> **Nota (Windows):** si PowerShell bloquea la ejecución de scripts locales, habilítalo para la sesión actual con:
> ```powershell
> Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
> ```
> Alternativamente, en **Símbolo del sistema (CMD)** puedes activar el entorno con:
> ```cmd
> .venv\Scripts\activate.bat
> ```

#### Linux / macOS (Bash / Zsh)
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 1.3. Instalar dependencias
Con el entorno virtual activado, actualiza `pip` e instala las librerías definidas en `requirements.txt`:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 1.4. Ejecutar la aplicación
Lanza la interfaz web con Streamlit desde la raíz del repositorio:
```bash
streamlit run src/ui/app.py
```

Tras arrancar el servidor, la aplicación se abrirá automáticamente en el navegador (por defecto en `http://localhost:8501`). Los conjuntos de datos de referencia se encuentran disponibles en la carpeta `data/`:
- `data/Dataset_Prevision_Demanda.csv` (enero 2025 – enero 2026)
- `data/Dataset_Optimizacion_Demanda.csv` (enero 2025 – noviembre 2026)

---

## 2. Manual de usuario

> *Pendiente de completar por Persona 3 (Interfaz gráfica y visualización) con el flujo paso a paso y las capturas de pantalla alojadas en `docs/img/`.*


## 2. Manual de usuario

La aplicación web en Streamlit (`src/ui/app.py`) está integrada en `develop` con `AppController` y utiliza `Scattergl` en Plotly para mantener fluidez en series temporales de gran volumen.

### 2.1. Exploración y carga de datos
Sube un CSV de demanda (o activa el dataset de ejemplo si está disponible), revisa los KPIs y filtra el rango de fechas para inspeccionar *Demanda Real vs Prevista vs Programada*.

![Carga de datos y exploración](docs/img/01_carga_datos.png)

### 2.2. Entrenamiento y comparación de modelos
Selecciona los algoritmos a evaluar, ajusta la proporción de validación temporal (o activa la validación por ventana móvil) y lanza el entrenamiento para consultar el modelo ganador, las métricas (`MAE`, `RMSE`, `MAPE`) y la tabla comparativa.

![Entrenamiento y métricas](docs/img/02_entrenamiento_metricas.png)

### 2.3. Predicción y guardado del modelo
Revisa la gráfica *Real vs Predicción* en el tramo de validación y guarda el modelo optimizado con el nombre deseado.

![Gráfica de predicción y guardado](docs/img/03_grafica_prediccion.png)

### 2.4. Carga y reentrenamiento
Selecciona un modelo guardado, comprueba sus métricas e hiperparámetros y sube un nuevo CSV para predecir o reentrenar comparando el resultado.

![Cargar y reentrenar modelo](docs/img/04_guardar_cargar_reentrenar.png)

## 3. Pruebas automatizadas e Integración Continua (CI)

### 3.1 Estructura de la suite de pruebas (Pytest)
- Pruebas unitarias (-m "not integration"): test_loader.py, test_persistence.py, test_features.py y test_trainer.py.
- Pruebas de integración y UI (-m "integration"): test_integration_pipeline.py (ciclo completo con datasets reales de REE) y test_ui_streamlit.py (AppTest de Streamlit).

### 3.2 Ejecución local de pruebas y cobertura
    PYTHONPATH=. python3 -m pytest --cov=src --cov-report=term-missing
    PYTHONPATH=. python3 -m pytest -m "not integration" -v
    PYTHONPATH=. python3 -m pytest -m "integration" -v

### 3.3 Integración Continua con GitHub Actions
Cada push o pull_request sobre las ramas develop y main ejecuta .github/workflows/ci.yml con dos jobs en paralelo: unit-tests (con cobertura) e integration-tests.
