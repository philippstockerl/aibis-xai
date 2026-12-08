# Changelog

Notable changes to this project, newest first. There are no releases yet, so entries are grouped by date.

## 2026-12-08

### Added
- Final notebook `2026-12-08_Exercise-2_XAI.ipynb`: EDA, machine learning, LIME and recommendations. It is the reference for every number.
- `src/settings.py` with every setting and path under the notebook's names.
- `src/data.py` for the clean table, key figures, risk groups, model inputs and the split.
- `src/whatif.py`: the notebook's overtime what-if, the one-employee what-if from David's app, and the levers and company policy from Manu's app, rebuilt on our forest.
- `src/prepare.py`: runs the pipeline once, compares 102 numbers with the notebook and saves the results in `artifacts/` only if all match. `--search` adds the random search, `--skip-check` saves anyway for experiments.
- Saved results in `artifacts/` (`results.joblib`, `model.joblib`, `meta.json`), so the dashboard starts at once.
- Dashboard pages in `src/views/`: Dashboard, Threshold & costs, What-if & LIME, Model & global XAI.
- `src/ui.py` with the shared style after David's app, readable column names and LIME conditions, and chart helpers.
- Design reference for the first two dashboard pages in `docs/dashboard_mockup.html`.
- Small grid in notebook 2.5 and `src/model.py` (`settingsGrid()`, `treeCurve()`, `gridSummary()`): 24 combinations of leaf size and columns per split, plus 25 to 800 trees, to justify the forest's settings next to Manu's random search. `prepare.py` runs it by default and checks 12 of its numbers; the Model & global XAI page shows it.
- `altair`, `joblib`, `numpy` and `scipy` as direct dependencies. They were already installed with the other packages; the versions stay the same.

### Changed
- The forest is now a pipeline: the five text columns are one-hot coded inside it (`makeForest()` in `src/model.py`, notebook 2.3), so a split can single out one category such as one job role. It still takes the 27 coded columns, so LIME, the what-if and the dashboard keep readable categories.
- The forest's settings are now chosen by the random search (notebook 2.5, `parameterSearch()`), run on the one-hot pipeline with class weights fixed to balanced, with the one-standard-error rule: the simplest draw within one standard error of the best (`simplestWithinOneError()`). Result: 243 trees, depth up to 6, at least 18 employees per leaf and 27 per split, 5 of 45 one-hot columns per split, 90% of the employees per tree.
- The warning threshold is now 0.53, the best F1 on out-of-fold training scores (notebook 2.7), instead of the fixed 0.5. `prepare.py` checks that `DECISION_THRESHOLD` equals the best-F1 threshold. The threshold options compare the standard 0.5, ours and the cheapest on training. New settings in `src/settings.py`: `ONE_HOT_COLUMNS`, `MAX_DEPTH`, `MIN_EMPLOYEES_PER_SPLIT`, `SAMPLE_PER_TREE`. `SEARCH_SPACE` no longer contains class weights.
- `scoreSettings()`, `outOfFoldScores()` and `parameterSearch()` set the forest's settings through `forestSettings()` (pipeline names such as `forest__min_samples_leaf`). `parameterSearch()` also returns the chosen draw, the standard error, how many draws lie within one standard error of the best and the range of all draws.
- The small grid and the tree curve always contain our own leaf size and number of trees.
- Dashboard simpler for management: the sidebar splits the pages into "For management" (Overview, Check an employee) and "Method details" (Threshold & costs, Model & global XAI). The overview speaks plain words ("about 6 in 10 leavers warned in advance" instead of ROC-AUC), has a "How to read" line under every chart, marks each driver as "can act", "partly" or "cannot", and shows the levers that remove the most warnings.
- Notebook rerun; `prepare.py` checks the new numbers. The Model & global XAI page describes the searched settings.
- `src/model.py` and `src/explain.py` now contain the notebook's calculations 1:1: four models, threshold check, test results, uncertainty, calibration and costs; LIME, permutation importance, averaged LIME, consistency, LIME stability and partial dependence.
- `src/app.py` only sets up the page and the sidebar: logo, links to the four pages and a warning when the saved results are out of date. The old pages Workforce, Prediction, Why and Actions are replaced.
- Dashboard charts use Altair instead of matplotlib.
- Light theme with a light grey sidebar in `.streamlit/config.toml`, so the university logo stays readable.
- Rewrote the README for the new structure: saved results, the four pages, the notebook, architecture, model, what-if and module reference.
- Project description in `pyproject.toml`.

### Removed
- `src/eda.py`. The EDA is in the notebook, the dashboard's figures come from `data.py`. The employee segments (K-means) are only in the notebook.
- `src/experiments.py`. Its column-drop check is part of the notebook (2.15) and the Model & global XAI page.

### Fixed
- What-if & LIME: "Back to the real values" now also resets the controls in the browser. Before, the edited values came back with the next click.
- Threshold & costs: the change against "no model" now has a sign (+1% costs more, −16% saves), and the card reads "cheapest on training".
- Value labels at the end of bars (Dashboard charts, LIME charts) are no longer cut off in narrow columns.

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
