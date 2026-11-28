# ProGrade: student risk prediction

Early-warning prototype that predicts which students are at risk of academic failure at three points in a term (week 4, 8 and 12), explains each prediction with SHAP, and shows the result in a Streamlit dashboard that sorts students into Low, Medium and High risk with a suggested action.

It is a complete small pipeline: star-schema data warehouse, ETL, feature engineering, three models, SHAP explainability, a PDF risk report per student, and the dashboard.

![ROC curves on the held-out test set](results/roc_curves.png)

## Results, honestly

Held-out test set at week 12 (33 students, 6 of them labelled at risk):

| Model | Accuracy | Precision | Recall | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.515 | 0.587 | 0.639 | 0.492 | 0.562 |
| Random forest | 0.636 | 0.389 | 0.389 | 0.389 | 0.469 |
| XGBoost | 0.667 | 0.393 | 0.407 | 0.400 | 0.463 |

Source: `results/metrics_table.csv`. Validation F1 per checkpoint is in `results/checkpoint_comparison.csv`.

What this means: on this test set the models are not better than chance, and the tree models score below 0.5 ROC-AUC. The test set is tiny, and the final feature set has only four inputs (`absences`, `age`, `sex_M`, `address_U`). So treat this repository as a working pipeline and dashboard, not as a validated predictor. Do not use it to make decisions about real students.

![Validation F1 by checkpoint](results/figure1_checkpoint_comparison.png)

## Quick start

```bash
git clone https://github.com/M1rwvn/student-risk-prediction-platform.git
cd student-risk-prediction-platform
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run dashboard/app.py
```

The dashboard loads the committed model (`models/xgb_model.joblib`) and test features, so it runs without downloading data. It shows the risk distribution, XGBoost F1 over the three checkpoints, the top SHAP drivers and a roster with a recommended action per tier (under 0.3 Low, up to 0.6 Medium, above that High).

`xgboost` is pinned below 3 because the committed model plus the SHAP explainer in the dashboard fail with xgboost 3. Student IDs in the roster (`STU-1000` and up) are generated for display; they are not real identifiers.

## What is in the repository

| Path | What it is |
|---|---|
| `src/etl/`, `src/etl_pipeline.py` | Extract, transform and load into a SQLite star schema (`schema.sql`, `src/models.py`) |
| `src/features/engineer.py` | Feature engineering per checkpoint |
| `src/explain/shap_reporter.py` | SHAP explanations and the per-student PDF report (needs `reportlab`, not in `requirements.txt`) |
| `notebooks/` | EDA, model training, evaluation and SHAP notebooks |
| `models/` | Trained logistic regression, random forest and XGBoost |
| `features/` | Train, validation and test splits for weeks 4, 8 and 12 |
| `results/` | Metrics, ROC curves, confusion matrices, SHAP plots |
| `reports/` | Example per-student risk report (PDF) |
| `paper/` | Data dictionary, EDA reports for three public student datasets, star-schema ERD |
| `dashboard/app.py` | Streamlit dashboard |

Data warehouse design: see `paper/data_dictionary.md` and `paper/star_schema_ERD.png`.

![SHAP summary](results/shap_summary_bar.png)

## Tests

`src/tests/test_etl.py` checks the ETL step (row counts, missing targets, class balance). It reads the raw datasets, which are not committed, so it fails with `FileNotFoundError` until you place them in `data/raw/`.

## Data

`paper/` holds EDA reports for the Kaggle Student Performance, UCI Student Performance and UCI Student Dropout and Success datasets. The raw files are not committed (`/data/*` is ignored). Fetch them from their original sources to rerun the notebooks. Check each dataset's own license before reuse.

## License

MIT, see `LICENSE`.

## More plots

All committed in the repo; the README above already shows the ROC curves, the per-checkpoint F1 and the SHAP summary bar.

![Confusion matrices for the three models on the held-out test set](results/confusion_matrices.png)

![Cross-dataset generalization: F1-macro 0.632 when trained and tested on the UCI data, 0.243 on an unseen Kaggle dataset - the model does not generalize](results/cross_dataset_benchmark.png)

![SHAP beeswarm: how each of the four final features pushes the risk probability up or down](results/shap_beeswarm.png)

Per-student SHAP explanations (waterfalls):

| High-risk student | Medium-risk student |
|---|---|
| <img src="results/shap_waterfall_high_risk.png" width="380"> | <img src="results/shap_waterfall_medium_risk.png" width="380"> |

| Low-risk student | A false positive the model was confident about |
|---|---|
| <img src="results/shap_waterfall_low_risk.png" width="380"> | <img src="results/shap_waterfall_false_positive_wrongly_confident.png" width="380"> |

From `paper/`:

![Star schema of the data warehouse: fact_student_risk with student, course, semester and demographics dimensions](paper/star_schema_ERD.png)

![Correlation heatmap of the features](paper/feature_correlation_heatmap.png)
