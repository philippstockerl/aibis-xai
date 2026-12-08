# aibis-xai

A proof of concept that analyses, predicts and explains employee attrition at the fictional company Passau MedCo. Built for Exercise 2 (Explainable AI) of the course *AI-Based Business Information Systems* at the University of Passau.

## Status

| Part | File | State |
|---|---|---|
| Final notebook: EDA, machine learning, LIME, recommendations | `2026-12-08_Exercise-2_XAI.ipynb` | Final |
| Calculations for the dashboard | `src/` | Same numbers as the notebook, checked by `prepare.py` |
| Dashboard | `src/app.py`, `src/views/` | Implemented, four pages |

## Installation

You need [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/). uv takes care of Python (3.12) and all packages.

```bash
git clone https://github.com/philippstockerl/aibis-xai.git
cd aibis-xai
uv sync
```

## Usage

Run all commands from the project folder.

### Dashboard

```bash
uv run streamlit run src/app.py
```

Opens the dashboard in the browser, usually at http://localhost:8501. Press `Ctrl+C` in the terminal to stop it. The dashboard only reads the saved results in `artifacts/`, so it starts at once.

The sidebar splits the pages into two groups.

| Group | Page | Shows |
|---|---|---|
| For management | Overview | one page in plain words: key figures, who leaves, what drives the warnings (marked "can act", "partly" or "cannot"), LIME for three employees, the levers that remove the most warnings and four recommendations. Every chart has a "How to read" line |
| For management | Check an employee | one employee with six editable inputs, a live LIME explanation and the levers that would lower the risk; the levers for all warned employees; a package of measures for the whole company with its costs |
| Method details | Threshold & costs | where HR draws the warning line: presets (ours = best F1, standard 0.5, cheapest, HR capacity), a slider, cost assumptions, the score distribution, the cost curve and a table of options |
| Method details | Model & global XAI | the checks behind the numbers: model choice, test results, uncertainty, calibration, permutation importance, averaged LIME, LIME stability and partial dependence |

### Saved results

```bash
uv run src/prepare.py
```

Runs the whole pipeline once (about 7 minutes) and saves the results for the dashboard in `artifacts/`. Before saving, it compares 102 numbers with the ones the notebook prints. If any number differs, it saves nothing and stops with an error, so the dashboard never shows other numbers than the notebook.

| Option | Effect |
|---|---|
| `--search` | also runs Manu's random search over 60 forest settings from notebook 2.5 (about 10 minutes more) |
| `--skip-check` | saves even if numbers differ from the notebook; for experiments only, the dashboard then shows a warning |

Run it again after changing the data or one of `settings.py`, `data.py`, `model.py`, `explain.py`, `whatif.py` and `prepare.py`. The dashboard's sidebar warns when the saved results no longer match the code or the data. Changes to `app.py`, `ui.py` or `views/` only need a restart of the dashboard.

The files in `artifacts/` are part of the repository, so the dashboard works right after cloning. Commit them again after running `prepare.py`.

### Notebook

`2026-12-08_Exercise-2_XAI.ipynb` is the reference for every number. To run it, open it in VS Code with the project's `.venv` as the kernel, or start Jupyter without adding it to the project:

```bash
uv run --with jupyter jupyter lab
```

## System architecture

```mermaid
flowchart LR
    csv[("data/attrition_dataset.csv")] --> prepare
    subgraph prepare ["prepare.py: once, about 7 minutes"]
        direction TB
        data["data.py<br/>clean table, inputs, split"] --> model["model.py<br/>models, threshold, calibration, costs"]
        model --> explain["explain.py<br/>LIME, importance, partial dependence"]
        explain --> whatif["whatif.py<br/>overtime and lever what-if"]
    end
    notebook[["final notebook"]] -. "102 numbers checked" .-> prepare
    prepare --> artifacts[("artifacts/<br/>results, model, meta")]
    artifacts --> app["app.py + views/<br/>four dashboard pages"]
```

| Stage | Module | Notebook part | Provides |
|---|---|---|---|
| Settings | `settings.py` | 0, 1.0, 2.0, 3.0, 4.0 | every setting and path, under readable names |
| Data | `data.py` | 1, 2.1, 2.2 | the clean table, key figures, risk groups, model inputs and the split |
| Model | `model.py` | 2.3 to 2.16 | the four models, threshold check, test results, uncertainty, calibration and costs |
| Explanations | `explain.py` | 3.1 to 3.9 | LIME for single employees, permutation importance, averaged LIME, consistency, stability and partial dependence |
| What-if | `whatif.py` | 4.2, plus David's and Manu's apps | the overtime what-if, one-employee what-if, levers and company policies |
| Pipeline | `prepare.py` | all | runs the stages in the notebook's order, checks the numbers and saves them |
| Dashboard | `app.py`, `ui.py`, `views/` | none | the four pages; `ui.py` holds the shared style and chart helpers |

Design rules:

- The calculations are the notebook's, 1:1. A change of a calculation goes into the notebook and `src/` together, otherwise `prepare.py` refuses to save.
- Modules calculate and return data; they draw nothing. Data comes in as arguments; only `data.loadRaw()` reads the CSV file.
- The dashboard does no heavy work. It reads `artifacts/` and only calculates live what the user changes: the what-if scores, LIME for an edited employee, the levers and the company policy.
- Text values are turned into number codes the same way everywhere (`data.encodeText`), so an edited employee is scored exactly like the training data.
- The three LIME examples share one explainer in the order high, borderline, low, because its random numbers carry over from one employee to the next. That gives the notebook's numbers.

## Model and explanations

### Inputs

- 27 inputs. `Attrition`, `Left` and `EmployeeNumber` are never inputs.
- `Age`, `Gender` and `MaritalStatus` are left out as sensitive attributes. Other columns can still stand in for them: all single employees have stock option level 0, so stock options largely reveal marital status, and job level and working years reflect age.
- Text columns are stored as number codes, and the forest's pipeline one-hot codes the five text columns (`BusinessTravel`, `Department`, `EducationField`, `JobRole`, `OverTime`) before training, so no category order is invented and the forest sees 45 columns. The pipeline learns the coding from the training folds only. LIME, the what-if and the importance still work on the 27 readable columns, so LIME shows values such as `Overtime: Yes`.
- 75% of the employees train the models and 25% test them (368 employees, 59 of them leavers), with the same share of leavers in both parts.

### Models

| Model | Settings | CV ROC-AUC |
|---|---|---|
| Always stays | baseline, predicts that nobody leaves | 0.500 |
| Decision tree | depth 4, at least 20 employees per leaf | 0.681 ± 0.061 |
| Logistic regression | one-hot text columns, scaled numbers | 0.836 ± 0.040 |
| **Random forest** (main model) | one-hot text columns; 243 trees, depth up to 6, at least 18 employees per leaf and 27 per split, 5 of 45 columns per split, 90% of employees per tree | 0.795 ± 0.031 |

All models use balanced class weights, because only 16.1% of employees left. We keep the forest although logistic regression ranks about as well: it finds combinations such as overtime × job level by itself, needs no scaling, LIME still explains it on readable categories, and it gives better precision and F1 at our threshold.

### Why these settings?

Notebook 2.5 chooses and checks the forest's settings, always with CV ROC-AUC on the 5 training folds:

- **Manu's random search (chooses the settings):** 60 random combinations of 6 settings (trees, depth, employees per leaf and per split, columns per split, share of employees per tree). Class weights stay balanced. The settings in `settings.py` follow the *one-standard-error rule*: of all draws that score within one standard error of the best, the simplest (most employees per leaf, then the shallowest and the fewest trees). It takes about 10 minutes, so `prepare.py` runs it only with `--search`.
- **Small grid (shows what each setting does):** 7 leaf sizes (1 to 40 employees) × 4 values for the columns per split (28 forests), then 25 to 800 trees with our other settings. It also records the ROC-AUC on the training folds themselves, which shows how much a forest memorises.

| Setting | Ours | What the search and the grid show |
|---|---|---|
| All settings | simplest draw within one standard error | The best draw (0.811) has only 3 employees per leaf and fits its training folds almost perfectly (training ROC-AUC 0.999). 33 of 60 draws lie within one standard error (0.018) of it; the simplest of them is ours (0.795, training ROC-AUC 0.90). It ranks as well within the noise but memorises much less. |
| Employees per leaf | 18 | With depth 6 the unseen score moves only from 0.801–0.804 (1 to 5 per leaf) to 0.793 (40 per leaf), while the training score falls from 0.945 to 0.860. 17 of 28 grid settings lie within one standard error (0.016) of the best. |
| Columns per split | 5 of 45 (log2) | log2 is the best column at every leaf size; 22 of 45 is the lowest. |
| Trees | 243 | No gain after about 100 trees (0.795; 0.797 with 800). |

### Threshold and calibration

- A warning means a risk score above 0.53: the best F1 on out-of-fold training scores (0.507 vs 0.482 at the standard 0.5). The rule is fixed on training data, so it does not depend on the test set or on cost assumptions.
- The risk score is not a probability, because the class weights push it up. Platt scaling translates it: a score of 0.53 means about a 24% real chance of leaving.
- Where to draw the line is a business decision. With the assumed costs (500 per talk, 25,000 per leaver, 30% of warned leavers stay after a talk) a missed leaver costs 50 talks, so lower lines are always cheaper: the cheapest line on training is 0.31, which needs 270 talks instead of 81. On the test set the standard 0.5 happens to be cheaper than 0.53 (1.21 vs 1.25 million); with 59 test leavers that is noise, so the rule stays. The costs are placeholders to be confirmed with HR and finance; the Threshold & costs page lets HR change them.

### Test results

| | Accuracy | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Always stays | 0.840 | 0 | 0 | 0 | 0.500 |
| Decision tree | 0.707 | 0.627 | 0.301 | 0.407 | 0.710 |
| Logistic regression | 0.780 | 0.610 | 0.383 | 0.471 | 0.793 |
| **Random forest** | 0.810 | 0.593 | 0.432 | 0.500 | 0.758 |

The forest finds 35 of the 59 leavers with 81 warnings. Accuracy alone is misleading: always predicting "stays" is 84% accurate and finds nobody. The test set is small: the middle 95% of 2,000 bootstrap redraws gives a ROC-AUC of 0.68 to 0.83, and six other splits give 0.740 to 0.820. The forest finds most leavers with overtime (29 of 34) but few without (6 of 25).

### Explanations

- **Single employees (LIME):** the three test employees with the highest risk score (0.87), the score closest to the threshold (0.53, a leaver just below the line) and the lowest score (0.16). Each explanation lists the eight strongest factors and the fit (R²) of LIME's simple model.
- **Whole model (permutation importance):** how much ROC-AUC drops when one column is shuffled, 30 times per column. Overtime matters most (0.76 → 0.66), about six times the next column, followed by stock options, job level, income and job satisfaction. 14 of 27 columns have a mean drop of 0.000 or less.
- **Averaged LIME:** the mean size of the LIME weights over 120 test employees agrees on the leaders (overtime, stock options, job level, income) but ranks department third, which adds nothing to the ranking of real leavers in permutation importance: LIME shows what moves the score, permutation importance what helps to tell leavers from stayers.
- **Checks:** the leading factors of each example employee reach LIME's top 5 in all 10 runs with different seeds; partial dependence shows in which direction the number columns act.

### What-if

The what-if parts show how the model reacts, not that a measure works in reality.

- **Overtime (notebook 4.2):** of the 52 warned test employees with overtime, 41 fall to or below the threshold without it.
- **One employee (David's app):** change overtime, stock options, income, business travel, work-life balance and job satisfaction. Unusual combinations get a warning, and training employees are marked, because the model knows their outcome.
- **Levers (Manu's app):** ten changes the company can make, such as reducing overtime, a raise, stock options or a promotion; each on its own and as the best combination of at most four.
- **Company policy (Manu's app):** a package of measures for all test employees, with the change in warnings and real chance of leaving, the risk levels, the departments and a cost estimate.

## Module reference

### `data.py`

| Function | Returns |
|---|---|
| `loadRaw()`, `dataChecks(raw)`, `cleanData(raw)` | the CSV file, checks for missing values, duplicates and constant columns, and the clean table with `Left` |
| `keyFigures(employees)`, `attritionBy(data, column)`, `headlinePattern(employees)`, `riskGroupTable(employees)` | the figures behind the dashboard's first page |
| `encodeText(table, categoryNames)` | text columns as number codes, as in training |
| `modelInputs(employees)`, `splitData(X, y)`, `makeFolds()` | inputs and target, the 75/25 split and the 5 cross-validation folds |

### `model.py`

| Function | Returns |
|---|---|
| `candidateModels(...)`, `compareModels(...)`, `trainModels(...)` | the four models, their cross-validation comparison and the trained models |
| `scoreSettings(...)`, `settingsGrid(...)`, `treeCurve(...)`, `gridSummary(grid)`, `parameterSearch(...)` | the small grid, the tree curve and Manu's random search (notebook 2.5) |
| `outOfFoldScores(...)`, `f1ByThreshold(actual, scores)` | the threshold check on training data |
| `testResults(...)`, `testTable(actual, testScores)`, `missedByOvertime(...)` | test results |
| `bootstrapRanges(...)`, `splitRobustness(X, y)`, `dropCheck(...)` | uncertainty: redraws, six other splits, leaving out a column |
| `fitCalibrator(scores, actual)`, `asProbability(calibrator, scores)`, `calibrationTable(...)`, `brierScores(...)` | calibration |
| `warningCounts(...)`, `totalCost(...)`, `costByThreshold(...)`, `thresholdOptions(...)` | talks, leavers found and costs for a threshold |

### `explain.py`

| Function | Returns |
|---|---|
| `chooseEmployees(riskById)`, `employeeProfiles(...)` | the three example employees and their profiles |
| `makeExplainer(XTrain, categoryNames)`, `explainRow(explainer, forest, row)`, `localExplanations(...)` | LIME factors and fit, also for an edited employee |
| `permutationImportance(forest, XTest, yTest)`, `averagedLime(...)`, `methodConsistency(...)` | global explanations and whether they agree |
| `limeStability(...)`, `partialDependenceCurves(forest, XTest)` | LIME over 10 seeds and partial dependence |

### `whatif.py`

| Function | Returns |
|---|---|
| `overtimeWhatIf(...)` | the notebook's overtime what-if |
| `employeeWhatIf(...)`, `plausibilityWarnings(row, medianIncome)` | score and real chance before and after changing one employee |
| `leverCatalogue(medianIncome)`, `singleLevers(...)`, `bestCombination(...)`, `leverEffectsOnGroup(...)` | Manu's levers |
| `applyPolicy(...)`, `policyEffect(...)`, `policyCosts(...)` | a package of measures for a group, its effect and its costs |

### `prepare.py`

| Function | Purpose |
|---|---|
| `runPipeline(runSearch)` | all results in the notebook's order, plus the forest and the calibrator |
| `parityCheck(results)` | compare 102 numbers with the notebook |
| `loadArtifacts()`, `outOfDateReasons(meta)` | used by the dashboard: load the results, and say why they may be out of date |

### Settings

Every setting is in `settings.py`, under the notebook's names and with a one-line reason: paths, seed, sensitive columns, split, model settings, threshold, cost assumptions, LIME settings and the what-if settings. A change there changes the results, so run `prepare.py` again; a change of a calculation also needs the notebook.

The dashboard's colours are in `ui.py` and `.streamlit/config.toml`. As configured, the dashboard only accepts connections from your own computer and Streamlit sends no usage statistics.

## Data

`data/attrition_dataset.csv` is the IBM HR Analytics sample dataset: 1,470 employees and 35 columns of fictional data. The target is `Attrition` (Yes/No), and 237 employees (16.1%) left.

There are no missing values and no duplicate rows. Cleaning removes `EmployeeCount`, `Over18` and `StandardHours`, which have the same value in every row.

## Limitations

- One snapshot without dates: the findings are associations, not causes, and there are no exit reasons such as retirement.
- Small test set: 59 leavers, so every test number comes with a wide range.
- Hidden sensitive information: stock options reflect marital status, job level and working years reflect age. A fairness check is needed before any use.
- The raw risk score is a ranking, not a probability; the calibrated chance is an estimate from few leavers.
- The model finds few leavers without overtime. It suits an early-warning list for HR conversations, never decisions about one person.
- LIME fits a simple model around one employee, which matches the random forest only partly (see the fit R²).
- Fictional IBM data: results must be confirmed on real HR data, with GDPR and the works council involved and a human in the loop.

## Technology

| Tool | Used for |
|---|---|
| Python 3.12 | programming language |
| uv | environment and dependencies |
| pandas, NumPy | data handling |
| scikit-learn, SciPy | models, cross-validation, calibration, permutation importance, partial dependence |
| LIME | local explanations |
| Streamlit | dashboard |
| Altair | dashboard charts (comes with Streamlit) |
| matplotlib | notebook charts |
| joblib | saved results in `artifacts/` |

## Project structure

```text
aibis-xai/
├── .streamlit/
│   └── config.toml
├── artifacts/                    saved results from prepare.py
│   ├── meta.json
│   ├── model.joblib
│   └── results.joblib
├── assets/
│   └── Logo_Uni-Passau.png
├── data/
│   └── attrition_dataset.csv
├── docs/
│   ├── AIBIS_Exercise2_XAI_FlowChart.drawio.png
│   └── dashboard_mockup.html     design reference for the first two pages
├── src/
│   ├── settings.py
│   ├── data.py
│   ├── model.py
│   ├── explain.py
│   ├── whatif.py
│   ├── prepare.py
│   ├── app.py
│   ├── ui.py
│   └── views/
│       ├── dashboard.py
│       ├── threshold.py
│       ├── whatif_lime.py
│       └── model_xai.py
├── 2026-12-08_Exercise-2_XAI.ipynb
├── pyproject.toml
├── uv.lock
├── CHANGELOG.md
└── README.md
```

Changes to the project are recorded in the [changelog](CHANGELOG.md).

## Troubleshooting

- The dashboard says there are no saved results: run `uv run src/prepare.py` once, then reload the page.
- The sidebar warns that the saved results may be out of date: run `prepare.py` again, then restart the dashboard.
- `prepare.py` stops with "Nothing saved: the results differ from the notebook": a calculation or setting changed. Change the notebook and `src/` together, or use `--skip-check` for an experiment.
- `ModuleNotFoundError`: run `uv sync`, and start scripts with `uv run`.
- The first LIME explanation of an edited employee takes a few seconds: LIME scores 5,000 made-up neighbours. The same inputs are fast the second time.
- Streamlit asks for an email address on the first start: leave it blank and press Enter.
- The dashboard has the default colours, or other settings are ignored: start it from the project folder, and restart it after editing `config.toml`.
- Teammates cannot open your `localhost` link: it only works on your computer. They can clone the repository and run the dashboard themselves.
