# Changelog

Notable changes to this project, newest first. There are no releases yet, so entries are grouped by date.

## 2026-12-03

### Added
- Employee segments with K-means: `getEmployeeSegments()` in `src/eda.py`.
- Elbow curve: `getElbowValues()` and `plotElbow()`.
- This changelog.
- Model in `src/model.py`: data preparation, train/test split, decision tree and random forest, and evaluation with a confusion matrix.
- Explanations in `src/explain.py`: LIME for three employees and permutation importance for the whole model.

### Changed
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
