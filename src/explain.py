"""Explanations (LIME, permutation importance, partial dependence), 1:1 as in the final notebook (sections 3.1-3.9)."""
import re
import numpy                        as np
import pandas                       as pd

from lime.lime_tabular              import LimeTabularExplainer
from sklearn.inspection             import partial_dependence, permutation_importance

from settings                       import (AVERAGED_LIME_EMPLOYEES, CLASS_NAMES, DECISION_THRESHOLD, IMPORTANCE_METRIC,
                                            IMPORTANCE_REPEATS, LIME_FACTORS, LIME_SAMPLES, LIME_SEED, PDP_COLUMNS,
                                            PDP_GRID_POINTS, PROFILE_COLUMNS, RANDOM_STATE, STABILITY_SEEDS, TOP_FACTORS)


# ----- The three example employees (notebook 3.1) -----
def chooseEmployees(riskById):
    """
    Row numbers of the test employees with the highest risk, the risk closest to the threshold and the lowest risk.
    """
    return {
        "High risk"     :   riskById.idxmax(),
        "Borderline"    :   (riskById - DECISION_THRESHOLD).abs().idxmin(),
        "Low risk"      :   riskById.idxmin(),
    }


def employeeProfiles(employees, chosenEmployees, riskById, yTest):
    """
    Readable profile of the three example employees, with risk score and what really happened.
    """
    profiles                    =   employees.loc[list(chosenEmployees.values()), PROFILE_COLUMNS]
    profiles.index              =   list(chosenEmployees)
    profiles["risk score"]      =   [round(riskById[index], 2) for index in chosenEmployees.values()]
    profiles["actually left"]   =   [bool(yTest[index]) for index in chosenEmployees.values()]
    profiles["row in data"]     =   list(chosenEmployees.values())
    return profiles


# ----- The LIME explainer (notebook 3.3) -----
def makeExplainer(XTrain, categoryNames, seed=LIME_SEED):
    """
    LIME explainer for the training data; text columns are marked as categories with readable names.
    """
    columnNames     =   list(XTrain.columns)

    return LimeTabularExplainer(
        XTrain.to_numpy(),
        feature_names           =   columnNames,
        class_names             =   CLASS_NAMES,
        categorical_features    =   [columnNames.index(column) for column in categoryNames],
        categorical_names       =   {columnNames.index(column): names for column, names in categoryNames.items()},
        random_state            =   seed,
    )


def explainRow(explainer, forest, row):
    """
    The strongest factors for one employee (a row of model inputs, also an edited one), and how well LIME's simple
    model fits (R²).
    """
    columnNames     =   list(row.index)

    def predictForLime(rows):
        """LIME passes plain number arrays; the forest expects a table with column names."""
        return forest.predict_proba(pd.DataFrame(rows, columns=columnNames))

    explanation     =   explainer.explain_instance(row.to_numpy(), predictForLime,
                                                   num_features=LIME_FACTORS, num_samples=LIME_SAMPLES)
    return pd.DataFrame(explanation.as_list(), columns=["factor", "weight"]), explanation.score


def explainEmployee(explainer, forest, XTest, index):
    """
    explainRow for the test employee in row `index`.
    """
    return explainRow(explainer, forest, XTest.loc[index])


# ----- Local explanation: the three employees (notebook 3.4) -----
def localExplanations(forest, XTrain, XTest, categoryNames, chosenEmployees):
    """
    LIME for the three example employees with one shared explainer.

    Order matters: the shared explainer's random numbers carry over from one employee to the next,
    so the notebook's order (high, borderline, low) gives the notebook's numbers.
    """
    sharedExplainer =   makeExplainer(XTrain, categoryNames)
    return {label: explainEmployee(sharedExplainer, forest, XTest, index) for label, index in chosenEmployees.items()}


# ----- Global explanation: permutation importance (notebook 3.5) -----
def permutationImportance(forest, XTest, yTest):
    """
    Drop in test ROC-AUC when one column is shuffled: mean and spread over 30 shuffles, and how many shuffles hurt.
    """
    shuffled        =   permutation_importance(forest, XTest, yTest, scoring=IMPORTANCE_METRIC,
                                               n_repeats=IMPORTANCE_REPEATS, random_state=RANDOM_STATE)
    importance      =   pd.DataFrame({
        "mean drop"             :   shuffled.importances_mean,
        "spread"                :   shuffled.importances_std,
        "shuffles that hurt"    :   (shuffled.importances > 0).sum(axis=1),
    }, index=list(XTest.columns))

    return importance.sort_values("mean drop", ascending=False)


# ----- Global explanation: LIME averaged over 120 employees (notebook 3.6) -----
def columnOf(factor, columnNames):
    """
    LIME writes conditions such as '1.00 < JobLevel <= 2.00'; return the column inside (longest name first).
    """
    for column in sorted(columnNames, key=len, reverse=True):
        if re.search(rf"(?<![A-Za-z]){column}(?![A-Za-z])", factor):
            return column
    return factor


def averagedLime(forest, XTrain, XTest, categoryNames):
    """
    Mean absolute LIME weight per column over 120 random test employees (a fresh explainer for each).
    """
    columnNames         =   list(XTrain.columns)
    averagedSample      =   np.random.RandomState(RANDOM_STATE).choice(XTest.index, AVERAGED_LIME_EMPLOYEES, replace=False)
    weightsPerEmployee  =   []

    for index in averagedSample:
        factors, _          =   explainEmployee(makeExplainer(XTrain, categoryNames), forest, XTest, index)
        sizeByColumn        =   factors["weight"].abs().groupby(factors["factor"].map(lambda f: columnOf(f, columnNames))).sum()
        weightsPerEmployee.append(sizeByColumn)

    return pd.concat(weightsPerEmployee, axis=1).fillna(0).mean(axis=1).sort_values(ascending=False)


# ----- Do the methods agree? (notebook 3.7) -----
def methodConsistency(importance, averaged, explanations, columnNames):
    """
    Top 5 columns of both global views and of the three local explanations, side by side.
    """
    consistency                     =   pd.DataFrame({
        "permutation importance"    :   list(importance.index[:TOP_FACTORS]),
        "averaged LIME"             :   list(averaged.index[:TOP_FACTORS]),
    }, index=range(1, TOP_FACTORS + 1))

    for label, (factors, _) in explanations.items():
        consistency[label]          =   [columnOf(factor, columnNames) for factor in factors["factor"].head(TOP_FACTORS)]

    return consistency


# ----- Is LIME stable? Partial dependence (notebook 3.8, 3.9) -----
def limeStability(forest, XTrain, XTest, categoryNames, chosenEmployees):
    """
    How often each factor lands in an employee's top 5 over 10 LIME runs with different seeds (notebook 3.8).
    """
    stability       =   {}

    for label, index in chosenEmployees.items():
        topFactors          =   [explainEmployee(makeExplainer(XTrain, categoryNames, seed), forest, XTest, index)[0]["factor"].head(TOP_FACTORS)
                                 for seed in STABILITY_SEEDS]
        stability[label]    =   pd.concat(topFactors).value_counts()

    return stability


def partialDependenceCurves(forest, XTest):
    """
    Average risk score when one number column is set to each grid value for all test employees (notebook 3.9).
    """
    curves          =   {}

    for column in PDP_COLUMNS:
        dependence      =   partial_dependence(forest, XTest.astype(float), [column], grid_resolution=PDP_GRID_POINTS, kind="average")
        curves[column]  =   pd.DataFrame({"value": dependence["grid_values"][0], "average risk": dependence["average"][0]})

    return curves
