# AutoML Data Science Copilot with Explainable AI Dashboard

An adaptive Streamlit platform for dataset intelligence, workflow recommendation, automated ML training, explainability, and AI-style data science guidance.

The app supports:

- Classification
- Regression
- Clustering
- Time-series forecasting
- NLP text classification
- Recommendation baselines

## Quick Start

```powershell
.\setup_local.ps1
.\run_app.ps1
```

Open `http://localhost:8501`.

For a fast demo, click **Load sample demo CSV**, keep target column `purchased`, and click **Analyze dataset**.

## Demo Datasets

- `sample_data.csv` - classification demo with target `purchased`
- `sample_timeseries.csv` - forecasting demo with target `sales` and time column `date`
- `sample_nlp.csv` - text classification demo with target `sentiment` and text column `review`
- `sample_recommendations.csv` - recommendation demo with user `user_id`, item `item_id`, rating `rating`

## What The Platform Does

1. Validates CSV uploads and reads data in memory.
2. Normalizes column names and profiles schema.
3. Detects numeric, categorical, text, datetime, identifier, and recommender columns.
4. Scores dataset health using missingness, duplicates, outliers, imbalance, and size.
5. Infers the best workflow or respects a manual workflow override.
6. Builds an AI-generated workflow trace.
7. Preprocesses features with missing-value handling, one-hot encoding, datetime expansion, text signals, and scaling.
8. Trains and compares models.
9. Shows task-specific metrics and explainability charts.
10. Exports a markdown report and persists the best model artifact.

## Metrics

Classification and NLP:

- Accuracy
- Precision
- Recall
- F1
- ROC-AUC when probability estimates are valid
- Confusion matrix

Regression:

- MAE
- RMSE
- R2

Clustering:

- Silhouette score
- Cluster counts
- Numeric cluster profiles

Time series:

- RMSE
- MAE
- MAPE
- Actual vs predicted forecast chart

Recommendation:

- MAE
- RMSE
- Top item recommendations

## Architecture

```text
app.py
  Streamlit UI, state, controls, tabs, report download

data_profiler.py
  Upload validation, schema profiling, health score, outliers, imbalance, task signals

recommender.py
  Task inference and model recommendations with advantages and limitations

ml_engine.py
  Training engines for tabular ML, clustering, time series, NLP, and recommendations

explain.py
  Human-readable explanations adapted for beginner, practitioner, or expert users

ai_assistant.py
  Local deterministic assistant for data-science Q&A

workflow.py
  AI-style workflow builder

report_exporter.py
  Markdown export

utils/
  preprocessing.py and visualization.py
```

## Security Notes

- Uploads are validated as CSV and read in memory.
- Raw uploads are not saved to disk.
- A configurable upload size limit is enforced.
- Model artifacts are saved separately under `artifacts/`, which is ignored by git.
- No external API calls are required, so dataset contents stay local.

## Environment Variables

```bash
AUTOML_MAX_UPLOAD_MB=100
AUTOML_RANDOM_STATE=42
AUTOML_ARTIFACT_DIR=artifacts
AUTOML_LOG_LEVEL=INFO
```

## Tests

```bash
python -m unittest discover -s tests
```

## Local Windows Helper Scripts

Docker is not required for this project. Use the PowerShell helpers instead:

```powershell
.\setup_local.ps1
.\run_app.ps1
```

`setup_local.ps1` installs the libraries from `requirements.txt`.
`run_app.ps1` starts Streamlit at `http://localhost:8501`.

## CI/CD

The GitHub Actions workflow in `.github/workflows/ci.yml` installs dependencies, compiles the project, and runs the unittest suite.

## Production Considerations

This is a strong hackathon and prototype-grade AutoML platform. Before regulated or mission-critical deployment, add authentication, persistent storage, model registry integration, cross-validation, drift monitoring, model cards, and human approval gates for high-risk decisions.
