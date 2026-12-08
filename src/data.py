"""Load and prepare the data, 1:1 as in the final notebook (sections 1.1-1.4, 1.8, 2.1, 2.2 and 4.3).

Only the calculations the dashboard needs; the full EDA stays in the notebook.
"""
import pandas                       as pd

from sklearn.model_selection        import StratifiedKFold, train_test_split

from settings                       import (CV_FOLDS, DATA_PATH, EXCLUDED_FROM_MODEL, ID_COLUMN, RANDOM_STATE,
                                            RISK_GROUPS, TARGET_CODING, TARGET_COLUMN, TEST_SHARE)


# ----- Load and clean (notebook 0, 1.1, 1.2) -----
def loadRaw(path=DATA_PATH):
    """
    Read the csv file exactly as delivered.
    """
    return pd.read_csv(path, encoding="utf-8-sig")


def dataChecks(raw):
    """
    Missing values, duplicate people (checked without the ID), unique ID and constant columns (notebook 1.1).
    """
    return {
        "missingValues"     :   int(raw.isna().sum().sum()),
        "duplicatePeople"   :   int(raw.drop(columns=ID_COLUMN).duplicated().sum()),
        "idIsUnique"        :   bool(raw[ID_COLUMN].is_unique),
        "constantColumns"   :   [column for column in raw.columns if raw[column].nunique() == 1],
    }


def cleanData(raw):
    """
    Drop the ID and the constant columns and add the target as 0/1 in the column "Left" (notebook 1.2).
    """
    constantColumns     =   [column for column in raw.columns if raw[column].nunique() == 1]
    employees           =   raw.drop(columns=[ID_COLUMN] + constantColumns)
    employees["Left"]   =   raw[TARGET_COLUMN].map(TARGET_CODING)

    assert employees["Left"].notna().all(), "Unknown value in the target column"
    return employees


# ----- Describe (notebook 1.3, 1.4, 1.8, 4.3) -----
def attritionBy(data, column):
    """
    Share who left (%), head count and leavers per group of `column` (one column or a list).
    """
    table                   =   data.groupby(column, observed=True)["Left"].agg(["mean", "size", "sum"])
    table.columns           =   ["attrition %", "employees", "leavers"]
    table["attrition %"]    =   (table["attrition %"] * 100).round(1)
    return table


def keyFigures(employees):
    """
    Head count, leavers, attrition rate and overtime share (notebook 1.4, without the medians of the EDA).
    """
    overtime        =   employees["OverTime"] == "Yes"

    return {
        "employees"         :   len(employees),
        "leavers"           :   int(employees["Left"].sum()),
        "attritionRate"     :   employees["Left"].mean() * 100,
        "overtime"          :   int(overtime.sum()),
        "overtimeShare"     :   overtime.mean() * 100,
    }


def headlinePattern(employees):
    """
    Attrition per job level and overtime, and the standout group: job level 1 with overtime (notebook 1.8).
    """
    headline        =   attritionBy(employees, ["JobLevel", "OverTime"])
    standout        =   headline.loc[(1, "Yes")]

    return headline, standout


def riskGroupTable(employees):
    """
    Attrition inside and outside each risk group behind the recommendations (notebook 4.3).
    """
    table           =   {}

    for name, condition in RISK_GROUPS.items():
        inGroup         =   employees.eval(condition)
        table[name]     =   {
            "employees"         :   int(inGroup.sum()),
            "attrition % group" :   round(employees.loc[inGroup, "Left"].mean() * 100, 1),
            "attrition % rest"  :   round(employees.loc[~inGroup, "Left"].mean() * 100, 1),
        }

    return pd.DataFrame(table).T.astype({"employees": int})


# ----- Model inputs and split (notebook 2.1, 2.2) -----
def encodeText(table, categoryNames):
    """
    Replace each text column by its position in the alphabetical category list (0, 1, 2, ...).

    Also used by the what-if page, so an edited employee is coded exactly like the training data.
    """
    coded           =   table.copy()

    for column, names in categoryNames.items():
        coded[column]   =   pd.Categorical(coded[column], categories=names).codes

    return coded


def modelInputs(employees):
    """
    The 27 model inputs (without the target and the sensitive columns), coded as numbers, and the target (notebook 2.1).

    Returns X, y, the text columns, the number columns and the category names of each text column.
    """
    inputs          =   employees.drop(columns=EXCLUDED_FROM_MODEL)
    textColumns     =   list(inputs.select_dtypes(exclude="number").columns)
    numberColumns   =   [column for column in inputs.columns if column not in textColumns]
    categoryNames   =   {column: sorted(inputs[column].unique()) for column in textColumns}

    X               =   encodeText(inputs, categoryNames)
    y               =   employees["Left"]

    return X, y, textColumns, numberColumns, categoryNames


def splitData(X, y):
    """
    Hold back 25% of the employees for the final test, with the same share of leavers in both parts (notebook 2.2).

    Returns XTrain, XTest, yTrain, yTest.
    """
    return train_test_split(X, y, test_size=TEST_SHARE, stratify=y, random_state=RANDOM_STATE)


def makeFolds():
    """
    The five cross-validation folds inside the training data (notebook 2.2).
    """
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
