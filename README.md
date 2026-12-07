# aibis-xai

A proof of concept that analyses, predicts and explains employee attrition at the fictional company Passau MedCo. Built for Exercise 2 (Explainable AI) of the course *AI-Based Business Information Systems* at the University of Passau.

## Status

| Part | File | State |
|---|---|---|
| Exploratory data analysis (EDA) | `src/eda.py` | Implemented |
| Machine learning model | `src/model.py` | Implemented |
| Explainability | `src/explain.py` | Implemented |
| Dashboard | `src/app.py` | Implemented, recommendations still to be written |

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

Opens the dashboard in the browser, usually at http://localhost:8501. Press `Ctrl+C` in the terminal to stop it.

| Page | Shows |
|---|---|
| Workforce | key figures, attrition by job level and overtime, attrition by a chosen factor, the workforce profile and facts about the data |
| Prediction | how many leavers the random forest finds, its false alarms, the confusion matrix and a comparison with the decision tree |
| Why | permutation importance for the whole model and LIME explanations for three employees |
| Actions | job level 1 employees who work overtime, other work factors, the employee segments and a placeholder for recommendations |

Charts and numbers are calculated from the data. Some headlines and captions are fixed text, so check them after changing the data or the settings.

### Single parts

Each script prints its results. A script that opens charts ends when you close them.

```bash
uv run src/eda.py
```

Prints the dataset summary, key figures, attrition by overtime, the employee segments and the elbow values. Opens the headline chart and the elbow curve.

```bash
uv run src/model.py
```

Tunes the random forest (randomized search for its settings, grid search for its threshold), trains both models, prints the chosen settings and the test scores and opens a confusion matrix for each. It takes about two minutes.

```bash
uv run src/explain.py
```

Explains three employees with LIME and ranks the columns for the whole model. It first tunes and trains the model, so it takes about two and a half minutes, then opens one chart per employee and one for the overall ranking.

```bash
uv run src/experiments.py
```

Compares model inputs: prints the tuned random forest's ROC AUC with the current inputs, without `StockOptionLevel` and without `OverTime`. It uses repeated 5-fold cross-validation on the training data only. ROC AUC is used because it does not depend on a threshold.

## System architecture

![Pipeline flowchart](docs/AIBIS_Exercise2_XAI_FlowChart.drawio.png)

The project is a pipeline of four modules in `src/`:

| Stage | Module | Takes | Provides |
|---|---|---|---|
| 1. EDA | `eda.py` | the CSV file | the cleaned table and the data for the dashboard |
| 2. Model | `model.py` | the cleaned table | trained models and their scores |
| 3. Explainability | `explain.py` | the results of `getModelResults()` | explanations for single employees and for the whole model |
| 4. Dashboard | `app.py` | the results of stages 1 to 3 | pages for a managerial audience |

Design rules:

- Only `eda.py` reads the CSV file. Other modules use `getCleanData()`.
- Functions return data. Printing happens only when a file is run directly.
- The dashboard displays results and leaves the calculations to the other modules.
- The dashboard caches the employee data, trained models, explanations and logo. Models and explanations are calculated when a page first needs them.
- The employee segments (K-means) describe the workforce. They are not an input to the model.

## Model and explanations

### Inputs

- `Attrition` and `Left` are never model inputs. `EmployeeNumber` is already removed in `eda.py`.
- `Gender`, `Age` and `MaritalStatus` are model inputs. They stay in the data so that the model and LIME show what the data contains, including patterns by age or marital status. Before using the model for decisions, check how it treats these groups.
- Text columns are turned into number codes. The category names are kept so that LIME can show them.

### Models

- A decision tree as the baseline (depth 4, at least 20 employees per leaf, balanced class weights, threshold 0.5).
- A random forest as the main model. Its settings and threshold are tuned on the training data only:
  - **Randomized search** (`tuneForest()`): 60 random combinations from `PARAM_DISTRIBUTIONS`, each scored with 5-fold stratified cross-validation (300 training runs). The combination with the highest mean ROC AUC wins.
  - **Threshold grid search** (`tuneThreshold()`): every training employee gets a risk score from a forest that did not see them (out-of-fold). Of the thresholds 0.05 to 0.90 in steps of 0.01, the one with the highest F1 score is used.
- Chosen settings: 244 trees, maximum depth 12, at least 2 employees per leaf and 11 per split, 30% of the columns per split, 70% of the employees per tree, no class weights. Cross-validated ROC AUC 0.813. Threshold 0.25.
- 75% of employees are used for training and 25% (368, of whom 59 left) for testing, with the same share of leavers in both parts. The test set is used once, after tuning.

| Hyperparameter | Meaning | Searched |
|---|---|---|
| `n_estimators` | number of trees | 200 to 600 |
| `max_depth` | maximum depth of a tree | 3 to 15 or unlimited |
| `min_samples_leaf` | minimum employees per leaf | 1 to 20 |
| `min_samples_split` | minimum employees to split a node | 2 to 30 |
| `max_features` | share of columns per split | sqrt, log2, 0.3, 0.5 |
| `class_weight` | extra weight for leavers | none, balanced, balanced_subsample |
| `max_samples` | share of employees per tree | 0.5 to 1.0 |

### Test results

| | Threshold | Accuracy | Recall | Precision | F1 | ROC AUC |
|---|---|---|---|---|---|---|
| Always predict "stayed" | | 0.840 | 0 | none | 0 | none |
| Decision tree | 0.50 | 0.736 | 0.627 | 0.330 | 0.433 | 0.710 |
| Random forest | 0.25 | 0.810 | 0.492 | 0.420 | 0.453 | 0.771 |

Accuracy alone is misleading here: always predicting "stayed" scores highest and finds nobody who leaves.

Compared with the earlier fixed settings (300 trees, at least 10 per leaf, balanced class weights, threshold 0.5), with the same inputs:

| Random forest | CV ROC AUC | CV F1 | Test ROC AUC | Test F1 |
|---|---|---|---|---|
| Fixed settings | 0.798 | 0.515 | 0.771 | 0.500 |
| Tuned settings and threshold | 0.813 | 0.536 | 0.771 | 0.453 |

Tuning improves both scores in cross-validation on 1,102 employees. On the test set the ROC AUC is unchanged and the F1 is lower. With 59 leavers in the test set, one leaver more or less moves the recall by 1.7 points, so the cross-validation figures are the more reliable comparison. The settings were not changed after looking at the test set. The rise in test ROC AUC from 0.757 (earlier version) to 0.771 comes from the new inputs `Gender`, `Age` and `MaritalStatus`, not from tuning.

### Explanations

- **Single employees (LIME):** the three test employees with the highest risk score, the score closest to the threshold (0.25) and the lowest score. Each explanation lists the eight strongest factors.
- **Whole model (permutation importance):** how much the ROC AUC drops when one column is shuffled. `OverTime` matters most, followed at a distance by `MonthlyIncome`, `Age`, `EnvironmentSatisfaction`, `JobSatisfaction` and `StockOptionLevel`.

## Module reference

### `eda.py`: data for the dashboard

`df` is the table returned by `getCleanData()`.

| Function | Returns |
|---|---|
| `getDatasetMetadata()` | dictionary: `rows`, `columns`, `missingValues`, `duplicateRows`, `removedColumns` |
| `getWorkforceProfile(df)` | dictionary: `keyFigures`, `numbers` (descriptive statistics), `categories` (counts and shares) |
| `getAttritionPatterns(df)` | dictionary with one attrition table per factor, such as `"OverTime"` or `"AgeBand"` |
| `getHeadlineFinding(df)` | dictionary: `rates` and `counts` by job level and overtime, and the `standout` group |
| `getEmployeeSegments(df)` | table with one row per segment: averages and attrition |
| `getElbowValues(df)` | inertia for 1 to 8 segments |

Attrition tables have the columns `attrition %`, `employees` and `leavers`.

### `eda.py`: data loading, helpers and charts

| Function | Purpose |
|---|---|
| `loadData()` | read the CSV file unchanged |
| `getCleanData()` | remove the constant columns and `EmployeeNumber`, and add `Left` (1 = left, 0 = stayed) |
| `addBands(df)` | add age, tenure and income bands |
| `attritionBy(df, column)` | attrition table for one column or a list of columns |
| `plotAttrition(table, title, average)` | horizontal bar chart of an attrition table |
| `plotHeadline(finding, average)` | attrition by job level and overtime |
| `plotElbow(values)` | elbow curve |

`average` is the company attrition rate in percent.

### `model.py`

| Function | Returns |
|---|---|
| `getModelResults(df)` | runs the whole pipeline: `models`, `thresholds`, `scores`, `forestParams`, `cvRocAuc`, `thresholdCurve`, `categoryNames`, `XTrain`, `XTest`, `yTest` |
| `encodeData(df)` | model inputs `X`, target `y` and the category names |
| `splitData(X, y)` | `XTrain`, `XTest`, `yTrain`, `yTest` |
| `getFolds()` | the 5-fold stratified cross-validation used for tuning |
| `tuneForest(XTrain, yTrain)` | fitted randomized search; `best_params_` are the forest settings |
| `tuneThreshold(model, XTrain, yTrain)` | threshold with the highest out-of-fold F1, and recall, precision and F1 per threshold |
| `buildModels(forestParams)` | untrained `"Decision tree"` and `"Random forest"` |
| `trainModels(XTrain, yTrain, forestParams)` | dictionary with the trained `"Decision tree"` and `"Random forest"` |
| `evaluateModel(model, XTest, yTest, threshold)` | `threshold`, `accuracy`, `recall`, `precision`, `f1`, `rocAuc`, `matrix` |
| `plotConfusionMatrix(matrix, title)` | confusion matrix chart |

### `explain.py`

`results` is the dictionary returned by `getModelResults(df)`.

| Function | Returns |
|---|---|
| `getExplanations(results)` | `employees` (`risk`, `left`, `fit`, `factors` for each) and `importance` |
| `buildExplainer(XTrain, categoryNames)` | LIME explainer |
| `explainEmployee(explainer, model, employee)` | factor table and fit of the explanation (0 to 1) |
| `getGlobalImportance(model, XTest, yTest)` | table with `importance` and `spread` per column |
| `plotExplanation(factors, title)` | chart for one employee |
| `plotImportance(table, count)` | chart of the most important columns |

All chart functions return a matplotlib figure.

### `app.py`

| Function | Purpose |
|---|---|
| `showWorkforce()`, `showPrediction()`, `showWhy()`, `showActions()` | draw one page each |
| `loadEmployees()`, `loadModelResults()`, `loadExplanations()`, `loadLogo()` | cached loaders |
| `showFigure(figure)` | show a chart and close it |
| `showAttrition(table, title, average)` | attrition chart with headcounts; groups under `SMALL_GROUP` employees are marked with `*` |

### Settings

Settings are constants at the top of each module.

| Module | Constants |
|---|---|
| `eda.py` | column lists, `SEGMENT_COUNT` |
| `model.py` | `EXCLUDE_COLUMNS`, `TEST_SHARE`, `RANDOM_STATE`, `CV_FOLDS`, `SEARCH_ITERATIONS`, `PARAM_DISTRIBUTIONS`, `THRESHOLD_GRID` |
| `explain.py` | `MODEL_NAME`, `FEATURE_COUNT` |
| `experiments.py` | `VARIANTS` |
| `app.py` | `LOGO_PATH`, `SMALL_GROUP`, `FACTOR_LABELS`, `COMPARISONS` |

The dashboard's colours and server settings are in `.streamlit/config.toml`. As configured, the dashboard only accepts connections from your own computer and Streamlit sends no usage statistics.

After changing a model setting, update the results in this file.

## Data

`data/attrition_dataset.csv` is the IBM HR Analytics sample dataset: 1,470 employees and 35 columns of fictional data. The target is `Attrition` (Yes/No), and 237 employees (16.1%) left.

There are no missing values and no duplicate rows. Duplicates are checked on the raw data, before any column is removed. Cleaning removes `EmployeeCount`, `Over18` and `StandardHours`, which have the same value in every row, and the ID `EmployeeNumber`, which says nothing about leaving.

## Limitations

- The data is a single snapshot without dates, so it shows no trends over time.
- The findings and explanations are associations. They do not show what causes someone to leave.
- The risk score is only a rough probability of leaving. It is meant for ranking employees and for the threshold, not as an exact percentage.
- More than half of the employees the random forest flags did not leave. It is not suited to decisions about individuals.
- The test set is small, so one employee more or less moves the recall by almost 2 points.
- LIME fits a simple model around one employee, which matches the random forest only partly.
- `Gender`, `Age` and `MaritalStatus` are model inputs. We have not tested how the model treats different groups.

## Technology

| Tool | Used for |
|---|---|
| Python 3.12 | programming language |
| uv | environment and dependencies |
| pandas | data handling |
| matplotlib | charts |
| scikit-learn | clustering, models and permutation importance |
| LIME | local explanations |
| Streamlit | dashboard |
| Pillow | loading the logo (installed together with Streamlit) |

## Project structure

```text
aibis-xai/
├── .streamlit/
│   └── config.toml
├── assets/
│   └── Logo_Uni-Passau.png
├── data/
│   └── attrition_dataset.csv
├── docs/
│   └── AIBIS_Exercise2_XAI_FlowChart.drawio.png
├── src/
│   ├── eda.py
│   ├── model.py
│   ├── experiments.py
│   ├── explain.py
│   └── app.py
├── pyproject.toml
├── uv.lock
├── CHANGELOG.md
└── README.md
```

Changes to the project are recorded in the [changelog](CHANGELOG.md).

## Troubleshooting

- `ModuleNotFoundError`: run `uv sync`, and start scripts with `uv run`.
- The script seems to hang: it is waiting for you to close the chart windows, or `explain.py` is still calculating.
- `KeyError` after editing `EXCLUDE_COLUMNS`: check the spelling of the column names.
- Streamlit asks for an email address on the first start: leave it blank and press Enter.
- The Prediction page takes about two minutes the first time: the random forest is being tuned. The Why page then takes about half a minute more: the explanations are being calculated.
- The dashboard shows old results after you edit `eda.py`, `model.py` or `explain.py`: stop it and start it again, because results are cached.
- The dashboard has the default colours, or other settings are ignored: start it from the project folder, and restart it after editing `config.toml`.
- Teammates cannot open your `localhost` link: it only works on your computer. They can clone the repository and run the dashboard themselves.
