"""The models and their checks, 1:1 as in the final notebook (sections 2.3-2.16).

Every function takes the data it needs as arguments, so prepare.py and the dashboard can call them in any order.
Only the random steps that share one random generator (bootstrap, LIME) must keep the notebook's order.
"""
import numpy                        as np
import pandas                       as pd

from scipy.special                  import logit
from sklearn.compose                import ColumnTransformer
from sklearn.dummy                  import DummyClassifier
from sklearn.ensemble               import RandomForestClassifier
from sklearn.linear_model           import LogisticRegression
from sklearn.metrics                import (accuracy_score, brier_score_loss, confusion_matrix, f1_score, precision_score,
                                            recall_score, roc_auc_score)
from sklearn.model_selection        import RandomizedSearchCV, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline               import Pipeline, make_pipeline
from sklearn.preprocessing          import OneHotEncoder, StandardScaler
from sklearn.tree                   import DecisionTreeClassifier

from settings                       import (BOOTSTRAP_RESAMPLES, CALIBRATION_BINS, CLASS_WEIGHT, COLUMNS_PER_SPLIT,
                                            COST_PER_LEAVER, COST_PER_TALK, CV_FOLDS, DECISION_THRESHOLD,
                                            GRID_COLUMNS_PER_SPLIT, GRID_LEAF_SIZES, GRID_TREE_COUNTS,
                                            LOGREG_MAX_ITERATIONS, MAX_DEPTH, MIN_EMPLOYEES_PER_LEAF,
                                            MIN_EMPLOYEES_PER_SPLIT, N_JOBS, NUMBER_OF_TREES, ONE_HOT_COLUMNS,
                                            RANDOM_STATE, ROBUSTNESS_SEEDS, SAMPLE_PER_TREE, SEARCH_DRAWS,
                                            SEARCH_SPACE, SHARE_KEPT_AFTER_TALK, TEST_SHARE, THRESHOLD_GRID,
                                            TREE_MAX_DEPTH, TREE_MIN_EMPLOYEES_LEAF)

FOREST_STEP         =   "forest"    # name of the forest inside its pipeline; its settings are set as "forest__<name>"


# ----- The four models (notebook 2.3) -----
def makeAlwaysStays():
    """
    Baseline: always predicts 'stays'.
    """
    return DummyClassifier(strategy="most_frequent")


def makeTree():
    """
    A single, readable decision tree.
    """
    return DecisionTreeClassifier(max_depth=TREE_MAX_DEPTH, min_samples_leaf=TREE_MIN_EMPLOYEES_LEAF,
                                  class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE)


def makeLogisticRegression(textColumns, numberColumns):
    """
    One-hot for text columns, scaling for numbers, then a balanced logistic regression.
    """
    preparation     =   ColumnTransformer([
        ("text",        OneHotEncoder(handle_unknown="ignore"),    textColumns),
        ("numbers",     StandardScaler(),                          numberColumns),
    ])
    return make_pipeline(preparation, LogisticRegression(class_weight=CLASS_WEIGHT, max_iter=LOGREG_MAX_ITERATIONS))


def textColumnsIn(table):
    """
    The one-hot columns that `table` contains (the column-drop check in 2.15 removes OverTime).
    """
    return [column for column in ONE_HOT_COLUMNS if column in table.columns]


def makeForest():
    """
    Main model (notebook 2.3): one-hot for the text columns, then the random forest with the settings the random
    search chose (settings.py). It takes the 27 coded columns, so LIME, the what-if and the dashboard see readable
    columns, while each split of the forest can single out one category, such as one job role.
    """
    oneHot          =   ColumnTransformer([("text", OneHotEncoder(handle_unknown="ignore", sparse_output=False), textColumnsIn)],
                                          remainder="passthrough", verbose_feature_names_out=False)
    forest          =   RandomForestClassifier(n_estimators=NUMBER_OF_TREES, max_depth=MAX_DEPTH,
                                               min_samples_leaf=MIN_EMPLOYEES_PER_LEAF,
                                               min_samples_split=MIN_EMPLOYEES_PER_SPLIT, max_features=COLUMNS_PER_SPLIT,
                                               max_samples=SAMPLE_PER_TREE, class_weight=CLASS_WEIGHT,
                                               random_state=RANDOM_STATE, n_jobs=N_JOBS)
    return Pipeline([("onehot", oneHot), (FOREST_STEP, forest)])


def forestSettings(**settings):
    """
    Forest settings by their scikit-learn names -> the names inside the pipeline ("forest__min_samples_leaf").
    """
    return {f"{FOREST_STEP}__{name}": value for name, value in settings.items()}


def candidateModels(textColumns, numberColumns):
    """
    The four models by name; each value builds a fresh, untrained model.
    """
    return {
        "Always stays"          :   makeAlwaysStays,
        "Decision tree"         :   makeTree,
        "Logistic regression"   :   lambda: makeLogisticRegression(textColumns, numberColumns),
        "Random forest"         :   makeForest,
    }


# ----- Which algorithm, which settings? (notebook 2.4, 2.5) -----
def compareModels(XTrain, yTrain, folds, textColumns, numberColumns):
    """
    ROC-AUC (mean and spread over the folds) and average precision of each model in cross-validation (notebook 2.4).
    """
    comparison      =   {}

    for name, makeModel in candidateModels(textColumns, numberColumns).items():
        scores              =   cross_validate(makeModel(), XTrain, yTrain, cv=folds, scoring=["roc_auc", "average_precision"])
        comparison[name]    =   {
            "ROC-AUC"           :   scores["test_roc_auc"].mean(),
            "± spread"          :   scores["test_roc_auc"].std(),
            "avg precision"     :   scores["test_average_precision"].mean(),
        }

    return pd.DataFrame(comparison).T


def scoreSettings(XTrain, yTrain, folds, **settings):
    """
    Our forest with some settings changed: CV ROC-AUC (mean, spread, standard error), average precision and the
    ROC-AUC on the training folds it learned from (close to 1 = it memorises them).
    """
    scores          =   cross_validate(makeForest().set_params(**forestSettings(**settings)), XTrain, yTrain, cv=folds,
                                       scoring=["roc_auc", "average_precision"], return_train_score=True)
    return {
        "ROC-AUC"           :   scores["test_roc_auc"].mean(),
        "± spread"          :   scores["test_roc_auc"].std(),
        "standard error"    :   scores["test_roc_auc"].std(ddof=1) / np.sqrt(CV_FOLDS),
        "avg precision"     :   scores["test_average_precision"].mean(),
        "training ROC-AUC"  :   scores["train_roc_auc"].mean(),
    }


def settingsGrid(XTrain, yTrain, folds):
    """
    Small grid (notebook 2.5): every combination of leaf size and columns per split, with our other settings.
    """
    return pd.DataFrame([
        {"employees per leaf": leaf, "columns per split": str(columns),
         **scoreSettings(XTrain, yTrain, folds, min_samples_leaf=leaf, max_features=columns)}
        for leaf in GRID_LEAF_SIZES for columns in GRID_COLUMNS_PER_SPLIT
    ])


def treeCurve(XTrain, yTrain, folds):
    """
    The number of trees from 25 to 800, with our other settings (notebook 2.5).
    """
    return pd.DataFrame([{"trees": trees, **scoreSettings(XTrain, yTrain, folds, n_estimators=trees)}
                         for trees in GRID_TREE_COUNTS]).set_index("trees")


def gridSummary(grid):
    """
    The best setting of the grid, ours, and how many settings lie within one standard error of the best (notebook 2.5).
    """
    best            =   grid.loc[grid["ROC-AUC"].idxmax()]
    ours            =   grid[(grid["employees per leaf"] == MIN_EMPLOYEES_PER_LEAF) & (grid["columns per split"] == COLUMNS_PER_SPLIT)].iloc[0]
    return {
        "best"              :   best,
        "ours"              :   ours,
        "within one error"  :   int((grid["ROC-AUC"] >= best["ROC-AUC"] - best["standard error"]).sum()),
    }


def simplestWithinOneError(draws, standardError):
    """
    The one-standard-error rule: of all draws that score within one standard error of the best, the simplest.
    Simplest = most employees per leaf (memorises least), then the shallowest trees, then the fewest trees.
    """
    prefix          =   f"param_{FOREST_STEP}__"
    candidates      =   draws[draws["mean_test_score"] >= draws["mean_test_score"].max() - standardError].copy()
    candidates["depth"] =   [np.inf if pd.isna(depth) else float(depth) for depth in candidates[f"{prefix}max_depth"]]   # no limit = deepest
    candidates      =   candidates.sort_values([f"{prefix}min_samples_leaf", "depth", f"{prefix}n_estimators"],
                                               ascending=[False, True, True])
    return candidates.index[0]


def parameterSearch(XTrain, yTrain, folds):
    """
    Manu's random search over 60 forest settings (notebook 2.5), on the one-hot pipeline with balanced class weights.
    The forest in settings.py is the simplest draw within one standard error of the best (one-standard-error rule).
    About 10 minutes, so prepare.py runs it only on request.
    """
    search          =   RandomizedSearchCV(makeForest(), forestSettings(**SEARCH_SPACE), n_iter=SEARCH_DRAWS,
                                           scoring="roc_auc", cv=folds, random_state=RANDOM_STATE)
    search.fit(XTrain, yTrain)

    draws           =   pd.DataFrame(search.cv_results_)
    best            =   draws.loc[search.best_index_]
    standardError   =   best["std_test_score"] / np.sqrt(CV_FOLDS)
    chosen          =   draws.loc[simplestWithinOneError(draws, standardError)]
    prefix          =   f"{FOREST_STEP}__"

    return {
        "bestScore"         :   search.best_score_,
        "bestSpread"        :   best["std_test_score"],
        "standardError"     :   standardError,
        "bestSettings"      :   {name.removeprefix(prefix): value for name, value in search.best_params_.items()},
        "chosenScore"       :   chosen["mean_test_score"],
        "chosenSettings"    :   {name.removeprefix(prefix): value for name, value in chosen["params"].items()},
        "withinOneError"    :   int((draws["mean_test_score"] >= search.best_score_ - standardError).sum()),
        "scoreRange"        :   (draws["mean_test_score"].min(), draws["mean_test_score"].max()),
    }


def trainModels(XTrain, yTrain, textColumns, numberColumns):
    """
    Train the decision tree, the logistic regression and the forest on the training data (notebook 2.6).
    """
    return {
        "Decision tree"         :   makeTree().fit(XTrain, yTrain),
        "Logistic regression"   :   makeLogisticRegression(textColumns, numberColumns).fit(XTrain, yTrain),
        "Random forest"         :   makeForest().fit(XTrain, yTrain),
    }


# ----- Which threshold? (notebook 2.7) -----
def outOfFoldScores(XTrain, yTrain, folds, classWeight=CLASS_WEIGHT):
    """
    Risk score of every training employee from a forest that did not see that employee.

    classWeight=None gives Manu's route: the same forest without class weights.
    """
    return cross_val_predict(makeForest().set_params(**forestSettings(class_weight=classWeight)), XTrain, yTrain,
                             cv=folds, method="predict_proba")[:, 1]


def f1ByThreshold(actual, scores):
    """
    F1 for every threshold of the grid.
    """
    return pd.Series([f1_score(actual, scores > threshold) for threshold in THRESHOLD_GRID], index=THRESHOLD_GRID)


# ----- Performance on the test set (notebook 2.8) -----
def testResults(actual, scores, threshold=DECISION_THRESHOLD):
    """
    Test-set metrics for one model's risk scores.
    """
    warned                              =   scores > threshold
    stays, falseAlarms, missed, found   =   confusion_matrix(actual, warned).ravel()
    return {
        "accuracy"      :   accuracy_score(actual, warned),
        "recall"        :   recall_score(actual, warned),
        "precision"     :   precision_score(actual, warned, zero_division=0),
        "F1"            :   f1_score(actual, warned),
        "ROC-AUC"       :   roc_auc_score(actual, scores),
        "warnings"      :   found + falseAlarms,
        "found"         :   found,
        "false alarms"  :   falseAlarms,
        "missed"        :   missed,
    }


def testTable(actual, testScores):
    """
    testResults for every model, as one table with whole-number counts.
    """
    table                   =   pd.DataFrame({name: testResults(actual, scores) for name, scores in testScores.items()}).T
    countColumns            =   ["warnings", "found", "false alarms", "missed"]
    table[countColumns]     =   table[countColumns].astype(int)
    return table


# ----- Uncertainty (notebook 2.9, 2.10) -----
def bootstrapRanges(actual, testRisk):
    """
    95% ranges for ROC-AUC, recall and precision from 2,000 redraws of the test set (notebook 2.9).

    `actual` is yTest as a numpy array.
    """
    random          =   np.random.RandomState(RANDOM_STATE)
    bootstrap       =   {"ROC-AUC": [], "recall": [], "precision": []}

    for _ in range(BOOTSTRAP_RESAMPLES):
        rows                =   random.randint(0, len(actual), len(actual))
        sampleActual        =   actual[rows]
        sampleRisk          =   testRisk[rows]
        if sampleActual.min() == sampleActual.max():
            continue                                            # skip a redraw with only stayers (or only leavers)
        sampleWarned        =   sampleRisk > DECISION_THRESHOLD
        sampleFound         =   (sampleWarned & (sampleActual == 1)).sum()
        bootstrap["ROC-AUC"].append(roc_auc_score(sampleActual, sampleRisk))
        bootstrap["recall"].append(sampleFound / sampleActual.sum())
        bootstrap["precision"].append(sampleFound / max(sampleWarned.sum(), 1))

    return pd.DataFrame({metric: np.percentile(values, [2.5, 97.5]) for metric, values in bootstrap.items()},
                        index=["lower 2.5%", "upper 97.5%"])


def splitRobustness(X, y):
    """
    The same forest on six other random 75/25 splits (notebook 2.10).
    """
    robustness      =   {}

    for seed in ROBUSTNESS_SEEDS:
        XA, XB, yA, yB      =   train_test_split(X, y, test_size=TEST_SHARE, stratify=y, random_state=seed)
        scores              =   makeForest().fit(XA, yA).predict_proba(XB)[:, 1]
        warned              =   scores > DECISION_THRESHOLD
        robustness[seed]    =   {
            "ROC-AUC"           :   roc_auc_score(yB, scores),
            "recall"            :   recall_score(yB, warned),
            "precision"         :   precision_score(yB, warned),
            "false alarms"      :   int((warned & (yB == 0)).sum()),
        }

    return pd.DataFrame(robustness).T.astype({"false alarms": int})


# ----- What does a risk score mean? Calibration (notebook 2.11) -----
def toLogOdds(scores):
    """
    Scores as log-odds, the scale Platt scaling works on (clipped so 0 and 1 stay finite).
    """
    return logit(np.clip(np.asarray(scores, dtype=float), 1e-6, 1 - 1e-6)).reshape(-1, 1)


def fitCalibrator(scores, actual):
    """
    Platt scaling: a logistic regression from out-of-fold scores to 'really left'. C=1e6: practically no penalty.
    """
    return LogisticRegression(C=1e6, max_iter=1000).fit(toLogOdds(scores), actual)


def asProbability(calibrator, scores):
    """
    Calibrated chance of leaving for raw risk scores (one number or many).
    """
    return calibrator.predict_proba(toLogOdds(np.atleast_1d(scores)))[:, 1]


def calibrationTable(actual, scores):
    """
    Per equal-sized score group: mean score vs share who actually left.
    """
    table           =   pd.DataFrame({"score": scores, "left": np.asarray(actual)})
    table["group"]  =   pd.qcut(table["score"], CALIBRATION_BINS, duplicates="drop")
    return table.groupby("group", observed=True).agg(meanScore=("score", "mean"), shareLeft=("left", "mean"), employees=("left", "size"))


def brierScores(yTest, yTrain, testRisk, calibratedTestRisk):
    """
    Brier score (mean squared error of the scores; lower is better) of the raw, calibrated and base-rate scores.
    """
    return {
        "raw"           :   brier_score_loss(yTest, testRisk),
        "calibrated"    :   brier_score_loss(yTest, calibratedTestRisk),
        "base rate"     :   brier_score_loss(yTest, np.full(len(yTest), yTrain.mean())),
    }


# ----- Who does the model miss? Is it only overtime? (notebook 2.12, 2.15) -----
def missedByOvertime(employees, XTest, yTest, testWarned):
    """
    Test leavers with and without overtime, and how many of each the forest warned about (notebook 2.12).
    """
    testLeavers         =   pd.DataFrame({
        "overtime"  :   employees.loc[XTest.index, "OverTime"],
        "warned"    :   testWarned,
    })[yTest == 1]

    table               =   testLeavers.groupby("overtime")["warned"].agg(leavers="size", found="sum")
    table["found %"]    =   (table["found"] / table["leavers"] * 100).round(0)
    return table


def dropCheck(XTrain, yTrain, folds):
    """
    Cross-validated ROC-AUC and F1 with all 27 inputs, without StockOptionLevel and without OverTime (notebook 2.15).
    """
    check           =   {}

    for label, dropped in [("all 27 inputs", []), ("without StockOptionLevel", ["StockOptionLevel"]), ("without OverTime", ["OverTime"])]:
        scores          =   cross_validate(makeForest(), XTrain.drop(columns=dropped), yTrain, cv=folds, scoring=["roc_auc", "f1"])
        check[label]    =   {"ROC-AUC": scores["test_roc_auc"].mean(), "F1": scores["test_f1"].mean()}

    return pd.DataFrame(check).T


# ----- Where to put the threshold? A business decision (notebook 2.16) -----
def warningCounts(actual, scores, threshold):
    """
    Talks (warnings), leavers found, leavers missed and false alarms at one threshold.
    """
    warned          =   scores > threshold
    return {
        "talks"             :   int(warned.sum()),
        "leavers found"     :   int((warned & (actual == 1)).sum()),
        "leavers missed"    :   int((~warned & (actual == 1)).sum()),
        "false alarms"      :   int((warned & (actual == 0)).sum()),
    }


def totalCost(actual, scores, threshold, costPerTalk=COST_PER_TALK, costPerLeaver=COST_PER_LEAVER,
              shareKept=SHARE_KEPT_AFTER_TALK):
    """
    Conversations for every warning + full cost of missed leavers + remaining cost of warned leavers who still go.

    The three cost values default to the notebook's; the threshold page lets HR change them.
    """
    warned          =   scores > threshold
    found           =   (warned & (actual == 1)).sum()
    missed          =   (~warned & (actual == 1)).sum()
    return costPerTalk * warned.sum() + costPerLeaver * (missed + (1 - shareKept) * found)


def costByThreshold(actual, scores, **costs):
    """
    totalCost for every threshold of the grid.
    """
    return pd.Series([totalCost(actual, scores, threshold, **costs) for threshold in THRESHOLD_GRID], index=THRESHOLD_GRID)


def thresholdOptions(actual, testRisk, bestThreshold, cheapestThreshold, **costs):
    """
    The four threshold options on the test set: no model, the standard 0.5, ours (best F1 on training) and cheapest on training (notebook 2.16).
    """
    options         =   {
        "no model (nobody warned)"                          :   1.0,
        "standard threshold (0.5)"                          :   0.5,
        f"ours = best F1 on training ({bestThreshold:.2f})" :   bestThreshold,
        f"cheapest on training ({cheapestThreshold:.2f})"   :   cheapestThreshold,
    }
    rows            =   []

    for label, threshold in options.items():
        counts          =   warningCounts(actual, testRisk, threshold)
        rows.append({
            "option"            :   label,
            "threshold"         :   threshold,
            "talks"             :   counts["talks"],
            "leavers found"     :   counts["leavers found"],
            "leavers missed"    :   counts["leavers missed"],
            "total cost"        :   int(round(totalCost(actual, testRisk, threshold, **costs))),
        })

    return pd.DataFrame(rows).set_index("option")
