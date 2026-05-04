# Bayesian Customer Churn Prediction

Predicción de abandono de clientes (churn) utilizando **Redes Neuronales Bayesianas (BNN)** con **Monte Carlo Dropout** y **ensambles**, implementadas en JAX + Flax + Optax sobre Google Colab con aceleración GPU.

---

## Dataset

El proyecto utiliza el dataset de [Kaggle Telco Customer Churn](https://www.kaggle.com/competitions/telco-customer-churn).

| Conjunto | Filas | Columnas |
|----------|-------|----------|
| Train    | 594,194 | 21 (incluye `Churn`) |
| Test     | 254,655 | 20 |

**Variable objetivo (`Churn`):**
- No: 77.48%
- Yes: 22.52%

**Features originales:** 3 numéricas (`tenure`, `MonthlyCharges`, `TotalCharges`) + 16 categóricas (género, servicios contratados, tipo de contrato, etc.).

---

## Pipeline

```
┌─────────────┐    ┌───────────────────┐    ┌──────────────────────┐
│ data_extrac  │───▶│ data_exploration   │───▶│ feature_engineering  │
│ (descarga)   │    │ (EDA, análisis)    │    │ (preprocesado, .npy) │
└─────────────┘    └───────────────────┘    └──────────────────────┘
                                                    │
                                   ┌────────────────┴────────────────┐
                                   ▼                                 ▼
                          ┌──────────────────┐           ┌──────────────────┐
                          │ baseline_model   │           │ bnn_model         │
                          │ (red determinista)│          │ (BNN MC Dropout)  │
                          └──────────────────┘           └──────────────────┘
```

### Grupo 1: Trabajo sobre los datos

1. **`data/data_extrac.ipynb`** — Descarga los CSVs desde Kaggle usando la API y los almacena en Google Drive.
2. **`data/data_exploration.ipynb`** — Análisis exploratorio: distribución de variables, valores faltantes, balance de clases, histogramas.
3. **`data/feature_engineering.ipynb`** — Transformación de 19 features a 46 mediante:
   - `RobustScaler` para variables numéricas
   - `OneHotEncoder` para categóricas
   - Transformación `log10(x+1)` para variables continuas
   - Split 60/20/20 (train/val/test)
   - Exporta `.npy` y `pipeline_churn.pkl`

### Grupo 2: Construcción del modelo

4. **`models/baseline_functional_model.ipynb`** — Red neuronal determinista como línea base (1500 épocas).
5. **`models/bnn_model.ipynb`** — Red Neuronal Bayesiana con MC Dropout + ensemble de 10 modelos (20 épocas).

---

## Arquitectura

Ambos modelos comparten la misma arquitectura base:

- **8 capas densas** de 128 neuronas con inicialización He Normal
- **LayerNorm** + **LeakyReLU** en cada capa
- **Dropout** (rate fijo 0.2) — activo durante inferencia en la BNN (MC Dropout)
- **Ensemble** de 10 modelos (solo BNN) entrenados con distintas semillas
- **30 pases Monte Carlo** durante inferencia
- **Batch size:** 4096 en GPU (JAX `device_put`)
- **Loss:** Binary Cross-Entropy con pesos balanceados por clase
- **Regularización:** Elastic Net (L1=1e-5, L2=1e-4)

---

## Resultados

### Baseline (red determinista) — 1500 épocas

| Métrica | Validación | Test |
|---------|-----------|------|
| ROC-AUC | 0.9008 | **0.9113** |
| F1-Score | 0.6675 | **0.6943** |
| Precisión | - | 0.6146 |
| Recall | - | 0.7978 |

Umbral óptimo calibrado: **0.625**

### BNN (MC Dropout + ensemble) — 20 épocas

| Métrica | Validación | Test |
|---------|-----------|------|
| ROC-AUC | 0.8945 | **0.8990** |
| F1-Score | 0.6602 | **0.6920** |
| Precisión | - | 0.6035 |
| Recall | - | 0.8109 |

Umbral óptimo calibrado: **0.746**

---

## Incertidumbre epistémica: el valor del paradigma bayesiano

La principal innovación del proyecto es el uso de la **incertidumbre epistémica** (Mutual Information) para segmentar las predicciones en dos grupos, permitiendo tomar decisiones diferenciadas según la confianza del modelo.

Mediante detección automática del **codo en la curva de recall** ordenada por incertidumbre creciente, se establece un umbral que separa:

### Predicciones de baja incertidumbre (~75% de los datos)

Predicciones en las que el modelo tiene alta certidumbre. Opera con una sensibilidad excepcional:

| Conjunto | AUC | F1 | Precisión | Recall |
|----------|-----|-----|-----------|--------|
| Validación (74.7%) | 0.9140 | 0.7516 | 0.6143 | **0.9678** |
| Test (75.0%) | 0.9145 | 0.7544 | 0.6184 | **0.9670** |

> **Recall del 96.7%** — el modelo detecta casi la totalidad de los casos de churn en este segmento.

### Predicciones de alta incertidumbre (~25% de los datos)

Predicciones donde el modelo muestra baja confianza. Se recomienda análisis complementario con otras herramientas:

| Conjunto | AUC | F1 | Precisión | Recall |
|----------|-----|-----|-----------|--------|
| Validación (25.3%) | 0.6809 | 0.1993 | 0.3506 | 0.1393 |
| Test (25.0%) | 0.6787 | 0.2040 | 0.3555 | 0.1431 |

**Umbral de incertidumbre en el codo:** 0.027

---

## Imágenes

### Distribución de variables numéricas
![Histogramas](images/data_histograms.png)

### Variables numéricas con transformación logarítmica
![Log Histograms](images/data_log_histograms.png)

### Curvas de entrenamiento — Baseline
![Training Curves](images/baseline_training_curves.png)

### Curvas de retención por incertidumbre epistémica — BNN
![Retention Curves](images/bnn_retention_curves.png)

---

## Tecnologías

| Herramienta | Uso |
|-------------|-----|
| **JAX** | Computación numérica acelerada en GPU |
| **Flax** | Redes neuronales (definición de arquitectura, `TrainState`) |
| **Optax** | Optimizadores y funciones de pérdida |
| **Scikit-learn** | Preprocesamiento, pipelines y métricas |
| **Kneed** | Detección automática del codo en curvas de retención |
| **Google Colab** | Entorno de ejecución con GPU T4 |

---

## Cómo ejecutar

1. Abre cada notebook en [Google Colab](https://colab.research.google.com/).
2. Configura tu token de Kaggle como secreto de Colab (`KAGGLE_API_TOKEN`).
3. Ejecuta en orden:
   ```
   data/data_extrac.ipynb → data/data_exploration.ipynb → data/feature_engineering.ipynb
   → models/baseline_functional_model.ipynb → models/bnn_model.ipynb
   ```
4. Requiere GPU (T4 o superior). Los datos se almacenan en `/content/drive/MyDrive/DS_and_AI/BNN/data/`.

---

## Licencia

MIT
