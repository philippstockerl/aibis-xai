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

Trains both models, prints their test scores and opens a confusion matrix for each.

```bash
uv run src/explain.py
```

Explains three employees with LIME and ranks the columns for the whole model. It takes about half a minute, then opens one chart per employee and one for the overall ranking.

```bash
uv run src/experiments.py
```

Compares model inputs: prints the random forest's F1 score with the current inputs, without `StockOptionLevel` and without `OverTime`. It uses repeated 5-fold cross-validation on the training data only.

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

- `Attrition`, `Left` and `EmployeeNumber` are never model inputs.
- `Gender`, `Age` and `MaritalStatus` are left out as sensitive attributes. Other columns can still stand in for them. In particular, all employees with the marital status `Single` have `StockOptionLevel` 0, so that column, which the model uses, largely reveals marital status.
- Text columns are turned into number codes. The category names are kept so that LIME can show them.

### Models

- A decision tree as the baseline (depth 4, at least 20 employees per leaf).
- A random forest as the main model (300 trees, at least 10 employees per leaf).
- Both use balanced class weights, because only 16.1% of employees left.
- The settings were compared with 5-fold cross-validation on the training data. That comparison is not part of the code.
- 75% of employees are used for training and 25% (368, of whom 59 left) for testing, with the same share of leavers in both parts.

### Test results

| | Accuracy | Recall | Precision | F1 | ROC AUC |
|---|---|---|---|---|---|
| Always predict "stayed" | 0.840 | 0 | none | 0 | none |
| Decision tree | 0.707 | 0.627 | 0.301 | 0.407 | 0.710 |
| Random forest | 0.818 | 0.610 | 0.450 | 0.518 | 0.757 |

Accuracy alone is misleading here: always predicting "stayed" scores highest and finds nobody who leaves.

### Explanations

- **Single employees (LIME):** the three test employees with the highest risk score, the score closest to 0.5 and the lowest score. Each explanation lists the eight strongest factors.
- **Whole model (permutation importance):** how much the ROC AUC drops when one column is shuffled. `OverTime` matters most, followed at a distance by `StockOptionLevel`, `MonthlyIncome`, `JobSatisfaction` and `JobLevel`.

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
| `getCleanData()` | remove constant columns and add `Left` (1 = left, 0 = stayed) |
| `addBands(df)` | add age, tenure and income bands |
| `attritionBy(df, column)` | attrition table for one column or a list of columns |
| `plotAttrition(table, title, average)` | horizontal bar chart of an attrition table |
| `plotHeadline(finding, average)` | attrition by job level and overtime |
| `plotElbow(values)` | elbow curve |

`average` is the company attrition rate in percent.

### `model.py`

| Function | Returns |
|---|---|
| `getModelResults(df)` | runs the whole pipeline: `models`, `scores`, `categoryNames`, `XTrain`, `XTest`, `yTest` |
| `encodeData(df)` | model inputs `X`, target `y` and the category names |
| `splitData(X, y)` | `XTrain`, `XTest`, `yTrain`, `yTest` |
| `trainModels(XTrain, yTrain)` | dictionary with `"Decision tree"` and `"Random forest"` |
| `evaluateModel(model, XTest, yTest)` | `accuracy`, `recall`, `precision`, `f1`, `rocAuc`, `matrix` |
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
| `model.py` | `EXCLUDE_COLUMNS`, `TEST_SHARE`, `RANDOM_STATE` |
| `explain.py` | `MODEL_NAME`, `FEATURE_COUNT` |
| `experiments.py` | `VARIANTS` |
| `app.py` | `LOGO_PATH`, `SMALL_GROUP`, `FACTOR_LABELS`, `COMPARISONS` |

The dashboard's colours and server settings are in `.streamlit/config.toml`. As configured, the dashboard only accepts connections from your own computer and Streamlit sends no usage statistics.

After changing a model setting, update the results in this file.

## Data

`data/emp_attrition.csv` is the IBM HR Analytics sample dataset: 1,470 employees and 35 columns of fictional data. The target is `Attrition` (Yes/No), and 237 employees (16.1%) left.

There are no missing values and no duplicate rows. Cleaning removes `EmployeeCount`, `Over18` and `StandardHours`, which have the same value in every row.

## Limitations

- The data is a single snapshot without dates, so it shows no trends over time.
- The findings and explanations are associations. They do not show what causes someone to leave.
- The risk score is not a probability of leaving, because of the class weighting.
- More than half of the employees the random forest flags did not leave. It is not suited to decisions about individuals.
- The test set is small, so one employee more or less moves the recall by almost 2 points.
- LIME fits a simple model around one employee, which matches the random forest only partly.
- Leaving out sensitive columns does not make the model fair. We have not fully tested how it treats different groups.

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
- The Why page takes about half a minute the first time: the explanations are being calculated.
- The dashboard shows old results after you edit `eda.py`, `model.py` or `explain.py`: stop it and start it again, because results are cached.
- The dashboard has the default colours, or other settings are ignored: start it from the project folder, and restart it after editing `config.toml`.
- Teammates cannot open your `localhost` link: it only works on your computer. They can clone the repository and run the dashboard themselves.
