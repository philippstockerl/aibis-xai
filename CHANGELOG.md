# Changelog

Notable changes to this project, newest first. There are no releases yet, so entries are grouped by date.

## 2026-12-07

### Added
- Randomized search for the random forest settings: `tuneForest()` in `src/model.py`, 60 combinations scored by 5-fold cross-validated ROC AUC on the training data.
- Grid search for the decision threshold: `tuneThreshold()`, highest F1 on out-of-fold risk scores of the training data.
- `getFolds()` and `buildModels()` in `src/model.py`.
- The dashboard's Prediction page names the threshold and how the model was tuned.

### Changed
- `EmployeeNumber` is now removed in `src/eda.py` (`DROP_COLUMNS`) instead of only in the model. The duplicate check still runs on the raw data.
- `Gender`, `Age` and `MaritalStatus` are now model inputs.
- `trainModels()` and `evaluateModel()` take the tuned settings and the threshold. `getModelResults()` also returns `thresholds`, `forestParams`, `cvRocAuc` and `thresholdCurve`.
- The borderline employee for LIME is the one closest to the threshold instead of 0.5.
- `src/experiments.py` uses the tuned forest and compares ROC AUC instead of F1 at 0.5.
- Updated the README with the new settings, test results and run times, and fixed the dataset file name.

## 2026-12-03

### Added
- Employee segments with K-means: `getEmployeeSegments()` in `src/eda.py`.
- Elbow curve: `getElbowValues()` and `plotElbow()`.
- This changelog.
- Model in `src/model.py`: data preparation, train/test split, decision tree and random forest, and evaluation with a confusion matrix.
- Explanations in `src/explain.py`: LIME for three employees and permutation importance for the whole model.
- `src/experiments.py` to compare model inputs with cross-validation.
- Dashboard in `src/app.py` with four pages: Workforce, Prediction, Why and Actions. The recommendations are still a placeholder.
- Dashboard theme and server settings in `.streamlit/config.toml`.
- University of Passau logo in `assets/`, shown in the dashboard sidebar.

### Changed
- Attrition charts use orange bars.
- Documented the dashboard and `experiments.py` in the README: how to run them, pages, settings and troubleshooting.
- Rewrote the README as a technical guide: installation, usage, system architecture with the pipeline flowchart, module reference, data and troubleshooting.
- Documented the model and explanations in the README: inputs, settings, test results, module reference and limitations.
- Gave the pipeline flowchart a white background so it is readable in dark mode.

### Removed
- `main.py`. Its K-means analysis now lives in `src/eda.py`.

## 2026-12-02

### Added
- Project structure in `src/`: `eda.py`, plus empty `model.py`, `explain.py` and `app.py`.
- Dashboard data in `eda.py`: dataset metadata, workforce profile, attrition patterns and the headline finding (job level and overtime).
- Age, tenure and income bands.
- Attrition chart and headline chart.
- Pipeline flowchart in `docs/`, including the data flow to the dashboard.
- Streamlit dependency.

### Fixed
- `plotHeadline()` crashed because of a wrong argument name.
- `getHeadlineFinding()` returned its `standout` entry under a misspelled name.

## 2026-11-26

### Added
- uv project setup (Python 3.12) with pandas, matplotlib, scikit-learn and LIME.
- IBM HR Analytics dataset in `data/`.
- First K-means clustering with an elbow plot, in `main.py`.

## 2026-11-21

### Added
- Initial repository with README.
