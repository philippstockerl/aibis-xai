# aibis-xai

A proof of concept that analyses, predicts and explains employee attrition at the fictional company Passau MedCo. Built for Exercise 2 (Explainable AI) of the course *AI-Based Business Information Systems* at the University of Passau.

## Status

| Part | File | State |
|---|---|---|
| Exploratory data analysis (EDA) | `src/eda.py` | Implemented |
| Machine learning model | `src/model.py` | Implemented |
| Explainability | `src/explain.py` | Planned |
| Dashboard | `src/app.py` | Planned |

## Installation

You need [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/). uv takes care of Python (3.12) and all packages.

```bash
git clone https://github.com/philippstockerl/aibis-xai.git
cd aibis-xai
uv sync
```

## Usage

Run the EDA from the project folder:

```bash
uv run src/eda.py
```

It prints the dataset summary, key figures, attrition by overtime, the employee segments and the elbow values. It then opens two charts (headline finding and elbow curve) and ends when you close them.

## System architecture

![Pipeline flowchart](docs/AIBIS_Exercise2_XAI_FlowChart.drawio.png)

The project is a pipeline of four modules in `src/`:

| Stage | Module | Takes | Provides |
|---|---|---|---|
| 1. EDA | `eda.py` | the CSV file | the cleaned table and the data for the dashboard |
| 2. Model *(planned)* | `model.py` | the cleaned table | trained models and their scores |
| 3. Explainability *(planned)* | `explain.py` | the trained model | explanations for single employees and for the whole model |
| 4. Dashboard *(planned)* | `app.py` | the results of stages 1 to 3 | pages for a managerial audience |

Design rules:

- Only `eda.py` reads the CSV file. Other modules use `getCleanData()`.
- Functions return data. Printing happens only when a file is run directly.
- The dashboard displays results and leaves the calculations to the other modules.
- The employee segments (K-means) describe the workforce. They are not an input to the model.

### Planned model and explanations

- A decision tree as the baseline and a random forest as the main model.
- A train/test split that keeps the share of leavers equal in both parts.
- Evaluation with recall, F1 and a confusion matrix, because only 16.1% of employees left.
- `Attrition`, `Left` and `EmployeeNumber` are never model inputs.
- `Gender`, `Age` and `MaritalStatus` are left out as sensitive attribute. Other columns can still partly stand in for them.
- LIME to explain the predictions for three employees.
- Permutation importance for the global view of the model.

## Module reference: `eda.py`

### Data for the dashboard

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

### Data loading, helpers and charts

| Function | Purpose |
|---|---|
| `loadData()` | read the CSV file unchanged |
| `getCleanData()` | remove constant columns and add `Left` (1 = left, 0 = stayed) |
| `addBands(df)` | add age, tenure and income bands |
| `attritionBy(df, column)` | attrition table for one column or a list of columns |
| `plotAttrition(table, title, average)` | horizontal bar chart of an attrition table |
| `plotHeadline(finding, average)` | attrition by job level and overtime |
| `plotElbow(values)` | elbow curve |

The chart functions return a matplotlib figure. `average` is the company attrition rate in percent.

Settings such as the column lists and the number of segments (`SEGMENT_COUNT`) are constants at the top of `eda.py`.

## Data

`data/emp_attrition.csv` is the IBM HR Analytics sample dataset: 1,470 employees and 35 columns of fictional data. The target is `Attrition` (Yes/No), and 237 employees (16.1%) left.

There are no missing values and no duplicate rows. Cleaning removes `EmployeeCount`, `Over18` and `StandardHours`, which have the same value in every row.

Limitations:

- The data is a single snapshot without dates, so it shows no trends over time.
- The findings are associations. They do not show what causes someone to leave.

## Technology

| Tool | Used for |
|---|---|
| Python 3.12 | programming language |
| uv | environment and dependencies |
| pandas | data handling |
| matplotlib | charts |
| scikit-learn | clustering and models |
| LIME | local explanations |
| Streamlit | dashboard |

## Project structure

```text
aibis-xai/
├── data/
│   └── emp_attrition.csv
├── docs/
│   └── AIBIS_Exercise2_XAI_FlowChart.drawio.png
├── src/
│   ├── eda.py
│   ├── model.py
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
- The script seems to hang: it is waiting for you to close the chart windows.
