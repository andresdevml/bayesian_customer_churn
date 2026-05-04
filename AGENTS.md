# AGENTS.md

## Environment
- **Google Colab only** — `google.colab.drive` and `google.colab.userdata` imports will fail locally. There is no local Python environment, `requirements.txt`, or `pyproject.toml`.
- Key dependencies: `jax`, `flax`, `optax`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `kneed`, `joblib`.

## Repository structure
- `data/` — Notebooks for data acquisition, exploration, and feature engineering
- `models/` — Notebooks for model definition, training, and evaluation

## Notebook execution order
1. `data/data_extrac.ipynb` — Downloads Kaggle competition CSVs, mounts Google Drive
2. `data/data_exploration.ipynb` — Exploratory data analysis on raw CSVs
3. `data/feature_engineering.ipynb` — Preprocessing pipeline (RobustScaler, OneHotEncoder, log transform), saves `.npy` files and `pipeline_churn.pkl`
4. `models/baseline_functional_model.ipynb` — Deterministic neural network baseline (1500 epochs)
5. `models/bnn_model.ipynb` — Bayesian Neural Network with MC Dropout + ensemble of 10 models (20 epochs)

Steps 1-3 must complete before running any model notebook — model notebooks load `.npy` arrays produced by step 3.

## Data location
- All data is expected at `/content/drive/MyDrive/DS_and_AI/BNN/data/` on Google Drive.
- Feature engineering outputs: `X_train.npy`, `X_val.npy`, `X_test.npy`, `y_train.npy`, `y_val.npy`, `y_test.npy`.
- Kaggle API token must be set as a Colab secret (`KAGGLE_API_TOKEN`) for data download.

## Frameworks
- Neural networks use **JAX + Flax + Optax** (not PyTorch or TensorFlow).
- Feature engineering uses `sklearn` pipelines: `RobustScaler` for numeric features, `OneHotEncoder` for categorical, `log10(x+1)` transform.
- Model evaluation uses `sklearn.metrics` (ROC-AUC, F1, precision, recall).

## Architecture
- Baseline: 8 dense layers × 128 units, LayerNorm, LeakyReLU, Dropout(0.2), weighted BCE loss.
- BNN: same architecture with MC Dropout enabled during inference, ensemble of 10 models, 30 MC passes, epistemic uncertainty via Mutual Information.
- Both use GPU data loading via `jax.device_put` for batch size 4096.
