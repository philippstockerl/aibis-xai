"""Run the whole pipeline once and save the results for the dashboard in artifacts/.

    python src/prepare.py               about 7 minutes
    python src/prepare.py --search      also runs Manu's random search from notebook 2.5 (about 10 minutes more)

Before saving, the results are compared with the numbers the final notebook prints. On any difference nothing is
saved, so the dashboard never shows other numbers than the notebook. Run this again after every change in the data
or in src/ (except app.py); the dashboard warns when the saved results are out of date.
"""
import argparse
import hashlib
import json
import sys
import time
import joblib
import numpy                        as np
import pandas                       as pd

from datetime                       import datetime
from importlib.metadata             import version
from pathlib                        import Path
from sklearn.metrics                import roc_auc_score

import data
import explain
import model
import whatif

from settings                      import (ARTIFACTS_PATH, COLUMNS_PER_SPLIT, DATA_PATH, DECISION_THRESHOLD,
                                            NEAR_ZERO_IMPORTANCE)

SOURCE_PATH         =   Path(__file__).resolve().parent
PIPELINE_FILES      =   ["settings.py", "data.py", "model.py", "explain.py", "whatif.py", "prepare.py"]   # app.py is not part of it
RESULTS_FILE        =   ARTIFACTS_PATH / "results.joblib"     # all numbers and tables
MODEL_FILE          =   ARTIFACTS_PATH / "model.joblib"       # forest and calibrator, for the live what-if and LIME
META_FILE           =   ARTIFACTS_PATH / "meta.json"          # when, with what, and whether the check passed


# ----- The pipeline, in the notebook's order -----
def runPipeline(runSearch=False):
    """
    Every calculation the dashboard shows, in the order of the notebook.

    Returns the results (numbers and tables) and the two fitted models the dashboard needs live.
    """
    started             =   time.time()

    def step(message):
        print(f"[{time.time() - started:4.0f} s]  {message}", flush=True)

    # ----- Data (notebook 1.1-1.4, 1.8, 2.1, 2.2) -----
    step("Data, inputs and split")
    raw                 =   data.loadRaw()
    employees           =   data.cleanData(raw)
    headline, standout  =   data.headlinePattern(employees)

    X, y, textColumns, numberColumns, categoryNames     =   data.modelInputs(employees)
    XTrain, XTest, yTrain, yTest                        =   data.splitData(X, y)
    folds                                               =   data.makeFolds()
    actual                                              =   yTest.to_numpy()

    # ----- Which algorithm, which settings? (notebook 2.4-2.6) -----
    step("Cross-validation of the four models")
    comparison          =   model.compareModels(XTrain, yTrain, folds, textColumns, numberColumns)

    step("Small grid over the forest settings and the number of trees (about 3 minutes)")
    settingsGrid        =   model.settingsGrid(XTrain, yTrain, folds)
    treeCurve           =   model.treeCurve(XTrain, yTrain, folds)

    if runSearch:
        step("Manu's random search over 60 forest settings (about 10 minutes)")
    search              =   model.parameterSearch(XTrain, yTrain, folds) if runSearch else None

    step("Training the final models")
    models              =   model.trainModels(XTrain, yTrain, textColumns, numberColumns)
    forest              =   models["Random forest"]

    # ----- Which threshold? (notebook 2.7) -----
    step("Threshold check on out-of-fold scores (with and without class weights)")
    outOfFoldScores     =   model.outOfFoldScores(XTrain, yTrain, folds)
    f1ByThreshold       =   model.f1ByThreshold(yTrain, outOfFoldScores)
    bestThreshold       =   f1ByThreshold.idxmax()
    unweightedOutOfFold =   model.outOfFoldScores(XTrain, yTrain, folds, classWeight=None)
    unweightedF1        =   model.f1ByThreshold(yTrain, unweightedOutOfFold)
    unweightedThreshold =   unweightedF1.idxmax()

    # ----- Test set and uncertainty (notebook 2.8-2.10) -----
    step("Test set, bootstrap and six other splits")
    testRisk            =   forest.predict_proba(XTest)[:, 1]
    testWarned          =   testRisk > DECISION_THRESHOLD
    testScores          =   {
        "Always stays"          :   np.zeros(len(yTest)),
        "Decision tree"         :   models["Decision tree"].predict_proba(XTest)[:, 1],
        "Logistic regression"   :   models["Logistic regression"].predict_proba(XTest)[:, 1],
        "Random forest"         :   testRisk,
    }
    bootstrap           =   model.bootstrapRanges(actual, testRisk)
    robustness          =   model.splitRobustness(X, y)

    # ----- Calibration and column-drop check (notebook 2.11, 2.15) -----
    step("Calibration and column-drop check")
    calibrator              =   model.fitCalibrator(outOfFoldScores, yTrain)
    unweightedCalibrator    =   model.fitCalibrator(unweightedOutOfFold, yTrain)
    calibratedTestRisk      =   model.asProbability(calibrator, testRisk)
    dropCheck               =   model.dropCheck(XTrain, yTrain, folds)

    # ----- Threshold as a business decision (notebook 2.16) -----
    trainingCosts       =   model.costByThreshold(yTrain.to_numpy(), outOfFoldScores)
    cheapestThreshold   =   trainingCosts.idxmin()

    # ----- Local explanations (notebook 3.1-3.4) -----
    step("LIME for the three example employees")
    riskById            =   pd.Series(testRisk, index=XTest.index)
    chosenEmployees     =   explain.chooseEmployees(riskById)
    explanations        =   explain.localExplanations(forest, XTrain, XTest, categoryNames, chosenEmployees)

    # ----- Global explanations (notebook 3.5-3.9) -----
    step("Permutation importance (30 shuffles per column)")
    importance          =   explain.permutationImportance(forest, XTest, yTest)

    step("LIME averaged over 120 employees")
    averagedLime        =   explain.averagedLime(forest, XTrain, XTest, categoryNames)

    step("LIME stability and partial dependence")
    stability           =   explain.limeStability(forest, XTrain, XTest, categoryNames, chosenEmployees)
    pdpCurves           =   explain.partialDependenceCurves(forest, XTest)
    # ----- What-if (notebook 4.2, then Manu's levers on the same warned test employees) -----
    step("What-if: overtime and Manu's levers")
    overtimeWhatIf      =   whatif.overtimeWhatIf(forest, XTest, testWarned, categoryNames)
    medianIncome        =   whatif.medianIncomeByLevel(employees)
    warnedReadable      =   whatif.readableEmployees(employees, list(XTest.index[testWarned]), forest)
    leverEffects        =   whatif.leverEffectsOnGroup(forest, warnedReadable, categoryNames, whatif.leverCatalogue(medianIncome))
    step("Pipeline done")

    results             =   {
        # data and inputs
        "dataChecks"                :   data.dataChecks(raw),
        "keyFigures"                :   data.keyFigures(employees),
        "headline"                  :   headline,
        "standout"                  :   standout,
        "riskGroupTable"            :   data.riskGroupTable(employees),
        "employees"                 :   employees,
        "textColumns"               :   textColumns,
        "numberColumns"             :   numberColumns,
        "categoryNames"             :   categoryNames,
        "XTrain"                    :   XTrain,
        "XTest"                     :   XTest,
        "yTrain"                    :   yTrain,
        "yTest"                     :   yTest,
        # models and test set
        "comparison"                :   comparison,
        "settingsGrid"              :   settingsGrid,
        "treeCurve"                 :   treeCurve,
        "gridSummary"               :   model.gridSummary(settingsGrid),
        "search"                    :   search,
        "testScores"                :   testScores,
        "testRisk"                  :   testRisk,
        "testTable"                 :   model.testTable(yTest, testScores),
        "bootstrap"                 :   bootstrap,
        "robustness"                :   robustness,
        "rocAucStages"              :   {
            "training (seen data)"      :   roc_auc_score(yTrain, forest.predict_proba(XTrain)[:, 1]),
            "cross-validation"          :   comparison.loc["Random forest", "ROC-AUC"],
            "test"                      :   roc_auc_score(yTest, testRisk),
        },
        "missedByOvertime"          :   model.missedByOvertime(employees, XTest, yTest, testWarned),
        "dropCheck"                 :   dropCheck,
        # threshold and calibration
        "outOfFoldScores"           :   outOfFoldScores,
        "f1ByThreshold"             :   f1ByThreshold,
        "bestThreshold"             :   bestThreshold,
        "unweightedOutOfFold"       :   unweightedOutOfFold,
        "unweightedF1"              :   unweightedF1,
        "unweightedThreshold"       :   unweightedThreshold,
        "calibratedTestRisk"        :   calibratedTestRisk,
        "thresholdAsProbability"    :   model.asProbability(calibrator, DECISION_THRESHOLD)[0],
        "unweightedAsProbability"   :   model.asProbability(unweightedCalibrator, unweightedThreshold)[0],
        "brier"                     :   model.brierScores(yTest, yTrain, testRisk, calibratedTestRisk),
        "calibrationRaw"            :   model.calibrationTable(yTest, testRisk),
        "calibrationCalibrated"     :   model.calibrationTable(yTest, calibratedTestRisk),
        "trainingCosts"             :   trainingCosts,
        "cheapestThreshold"         :   cheapestThreshold,
        "thresholdOptions"          :   model.thresholdOptions(actual, testRisk, bestThreshold, cheapestThreshold),
        # explanations
        "riskById"                  :   riskById,
        "chosenEmployees"           :   chosenEmployees,
        "profiles"                  :   explain.employeeProfiles(employees, chosenEmployees, riskById, yTest),
        "explanations"              :   explanations,
        "importance"                :   importance,
        "nearZero"                  :   int((importance["mean drop"] < NEAR_ZERO_IMPORTANCE).sum()),
        "averagedLime"              :   averagedLime,
        "consistency"               :   explain.methodConsistency(importance, averagedLime, explanations, list(XTrain.columns)),
        "stability"                 :   stability,
        "pdpCurves"                 :   pdpCurves,
        # what-if
        "overtimeWhatIf"            :   overtimeWhatIf,
        "medianIncomeByLevel"       :   medianIncome,
        "leverEffects"              :   leverEffects,
    }

    return results, {"forest": forest, "calibrator": calibrator}


# ----- Check against the notebook -----
def notebookNumbers(results):
    """
    (what, value here, value the notebook prints, decimals) for the numbers the final notebook prints.

    A number matches when it rounds to the notebook's value; decimals=None means exactly equal (counts, names, lists).
    """
    r                   =   results
    forestTest          =   r["testTable"].loc["Random forest"]
    options             =   r["thresholdOptions"]
    missed              =   r["missedByOvertime"]
    explanations        =   r["explanations"]
    grid                =   r["gridSummary"]
    byLeaf              =   r["settingsGrid"][r["settingsGrid"]["columns per split"] == COLUMNS_PER_SPLIT].set_index("employees per leaf")

    checks              =   [
        # data (notebook 1.2, 1.8, 2.2)
        ("employees",                           r["keyFigures"]["employees"],                           1470,       None),
        ("leavers",                             r["keyFigures"]["leavers"],                             237,        None),
        ("attrition rate %",                    r["keyFigures"]["attritionRate"],                       16.1,       1),
        ("job level 1 + overtime: left %",      r["standout"]["attrition %"],                           52.6,       1),
        ("job level 1 + overtime: leavers",     int(r["standout"]["leavers"]),                          82,         None),
        ("job level 1 + overtime: employees",   int(r["standout"]["employees"]),                        156,        None),
        ("model inputs",                        r["XTrain"].shape[1],                                   27,         None),
        ("training / test employees",           [len(r["yTrain"]), len(r["yTest"])],                    [1102, 368], None),
        ("training / test leavers",             [int(r["yTrain"].sum()), int(r["yTest"].sum())],        [178, 59],  None),
        # which algorithm? (notebook 2.4)
        ("CV ROC-AUC decision tree",            r["comparison"].loc["Decision tree", "ROC-AUC"],        0.681,      3),
        ("CV ROC-AUC logistic regression",      r["comparison"].loc["Logistic regression", "ROC-AUC"],  0.836,      3),
        ("CV ROC-AUC random forest",            r["comparison"].loc["Random forest", "ROC-AUC"],        0.795,      3),
        ("CV spread random forest",             r["comparison"].loc["Random forest", "± spread"],       0.031,      3),
        ("CV avg precision random forest",      r["comparison"].loc["Random forest", "avg precision"],  0.54,      3),
        # which settings? small grid (notebook 2.5)
        ("grid: our CV ROC-AUC",                grid["ours"]["ROC-AUC"],                                0.795,      3),
        ("grid: best CV ROC-AUC",               grid["best"]["ROC-AUC"],                                0.804,      3),
        ("grid: best setting",                  [int(grid["best"]["employees per leaf"]), grid["best"]["columns per split"]],
                                                                                                        [2, 'log2'], None),
        ("grid: standard error of the best",    grid["best"]["standard error"],                         0.016,      3),
        ("grid: settings within one error",     grid["within one error"],                               17,         None),
        ("grid: training ROC-AUC, 1 per leaf",  byLeaf.loc[1, "training ROC-AUC"],                      0.945,      3),
        ("grid: training ROC-AUC, 5 per leaf",  byLeaf.loc[5, "training ROC-AUC"],                      0.939,      3),
        ("grid: training ROC-AUC, 10 per leaf", byLeaf.loc[10, "training ROC-AUC"],                     0.93,      3),
        ("grid: CV ROC-AUC, 40 per leaf",       byLeaf.loc[40, "ROC-AUC"],                              0.793,      3),
        ("grid: avg precision, 40 per leaf",    byLeaf.loc[40, "avg precision"],                        0.541,      3),
        ("trees: CV ROC-AUC with 100",          r["treeCurve"].loc[100, "ROC-AUC"],                     0.795,      3),
        ("trees: CV ROC-AUC with 800",          r["treeCurve"].loc[800, "ROC-AUC"],                     0.797,      3),
        # which threshold? (notebook 2.7)
        ("best-F1 threshold",                   r["bestThreshold"],                                     0.53,       2),
        ("our threshold is the best-F1 threshold", bool(abs(r["bestThreshold"] - DECISION_THRESHOLD) < 1e-9),    True,       None),
        ("best F1",                             r["f1ByThreshold"].max(),                               0.507,      3),
        ("F1 at the standard threshold 0.5",   r["f1ByThreshold"].loc[0.5],             0.482,      3),
        ("unweighted best-F1 threshold",        r["unweightedThreshold"],                               0.22,       2),
        ("unweighted best F1",                  r["unweightedF1"].max(),                                0.517,      3),
        # test set (notebook 2.8)
        ("test accuracy",                       forestTest["accuracy"],                                 0.81,      3),
        ("test recall",                         forestTest["recall"],                                   0.593,      3),
        ("test precision",                      forestTest["precision"],                                0.432,      3),
        ("test F1",                             forestTest["F1"],                                       0.5,      3),
        ("test ROC-AUC",                        forestTest["ROC-AUC"],                                  0.758,      3),
        ("warnings / found / false alarms / missed",
                                                [int(forestTest[c]) for c in ["warnings", "found", "false alarms", "missed"]],
                                                                                                        [81, 35, 46, 24], None),
        ("test ROC-AUC decision tree",          r["testTable"].loc["Decision tree", "ROC-AUC"],         0.710,      3),
        ("test ROC-AUC logistic regression",    r["testTable"].loc["Logistic regression", "ROC-AUC"],   0.793,      3),
        # uncertainty (notebook 2.9, 2.10)
        ("bootstrap ROC-AUC lower",             r["bootstrap"].loc["lower 2.5%", "ROC-AUC"],            0.68,       2),
        ("bootstrap ROC-AUC upper",             r["bootstrap"].loc["upper 97.5%", "ROC-AUC"],           0.83,       2),
        ("bootstrap recall lower",              r["bootstrap"].loc["lower 2.5%", "recall"],             0.47,       2),
        ("bootstrap recall upper",              r["bootstrap"].loc["upper 97.5%", "recall"],            0.72,       2),
        ("bootstrap precision lower",           r["bootstrap"].loc["lower 2.5%", "precision"],          0.32,       2),
        ("bootstrap precision upper",           r["bootstrap"].loc["upper 97.5%", "precision"],         0.55,       2),
        ("six splits: mean ROC-AUC",            r["robustness"]["ROC-AUC"].mean(),                      0.786,      3),
        ("six splits: min ROC-AUC",             r["robustness"]["ROC-AUC"].min(),                       0.74,      3),
        ("six splits: max ROC-AUC",             r["robustness"]["ROC-AUC"].max(),                       0.82,      3),
        ("six splits: false alarms",            r["robustness"]["false alarms"].tolist(),               [38, 57, 48, 50, 45, 48], None),
        # calibration (notebook 2.11)
        ("mean raw test score",                 r["testRisk"].mean(),                                   0.413,      3),
        ("mean calibrated test score",          r["calibratedTestRisk"].mean(),                         0.162,      3),
        ("our threshold as a probability",          r["thresholdAsProbability"],                            0.237,      3),
        ("unweighted best-F1 line as a probability", r["unweightedAsProbability"],                           0.247,      3),
        ("Brier raw",                           r["brier"]["raw"],                                      0.18,      3),
        ("Brier calibrated",                    r["brier"]["calibrated"],                               0.115,      3),
        ("Brier base rate",                     r["brier"]["base rate"],                                0.135,      3),
        # misses, seen data, column drop (notebook 2.12, 2.13, 2.15)
        ("overtime leavers found / all",        [int(missed.loc["Yes", "found"]), int(missed.loc["Yes", "leavers"])], [29, 34], None),
        ("other leavers found / all",           [int(missed.loc["No", "found"]), int(missed.loc["No", "leavers"])],   [6, 25],  None),
        ("training ROC-AUC (seen data)",        r["rocAucStages"]["training (seen data)"],              0.899,      3),
        ("CV ROC-AUC without StockOptionLevel", r["dropCheck"].loc["without StockOptionLevel", "ROC-AUC"], 0.782,   3),
        ("CV ROC-AUC without OverTime",         r["dropCheck"].loc["without OverTime", "ROC-AUC"],      0.771,      3),
        # threshold as a business decision (notebook 2.16)
        ("cheapest threshold on training",      r["cheapestThreshold"],                                 0.31,       2),
        ("talks per option",                    options["talks"].tolist(),                              [0, 94, 81, 270], None),
        ("total cost per option",               options["total cost"].tolist(),                         [1475000, 1214500, 1253000, 1227500], None),
        # local explanations (notebook 3.1, 3.4)
        ("rows of the three employees",         [int(row) for row in r["chosenEmployees"].values()],    [688, 525, 1288], None),
        ("LIME fit high risk",                  explanations["High risk"][1],                           0.77,       2),
        ("LIME fit borderline",                 explanations["Borderline"][1],                          0.69,       2),
        ("LIME fit low risk",                   explanations["Low risk"][1],                            0.59,       2),
        ("LIME top weight high risk",           explanations["High risk"][0]["weight"].iloc[0],         0.156,      3),
        ("LIME top weight borderline",          explanations["Borderline"][0]["weight"].iloc[0],        -0.157,      3),
        ("LIME top weight low risk",            explanations["Low risk"][0]["weight"].iloc[0],          -0.157,     3),
        ("LIME factors high risk",              explanations["High risk"][0]["factor"].tolist(),
                                                ['OverTime=Yes', 'StockOptionLevel <= 0.00', 'MonthlyIncome <= 2944.00', 'JobLevel <= 1.00', 'YearsAtCompany <= 3.00', 'Department=Sales', 'TotalWorkingYears <= 6.00', 'YearsWithCurrManager <= 2.00'], None),
        # global explanations (notebook 3.5-3.8)
        ("importance top 5",                    list(r["importance"].index[:5]),
                                                ['OverTime', 'StockOptionLevel', 'JobLevel', 'MonthlyIncome', 'JobSatisfaction'], None),
        ("importance OverTime",                 r["importance"].loc["OverTime", "mean drop"],           0.0952,     4),
        ("importance StockOptionLevel",         r["importance"].loc["StockOptionLevel", "mean drop"],   0.0156,     4),
        ("columns with about zero importance",  r["nearZero"],                                          14,         None),
        ("averaged LIME top 5",                 list(r["averagedLime"].index[:5]),
                                                ['OverTime', 'StockOptionLevel', 'Department', 'JobLevel', 'MonthlyIncome'], None),
        ("averaged LIME OverTime",              r["averagedLime"].loc["OverTime"],                      0.157,      3),
        ("averaged LIME StockOptionLevel",      r["averagedLime"].loc["StockOptionLevel"],              0.049,      3),
        ("stability high risk: JobLevel",       int(r["stability"]["High risk"].get("JobLevel <= 1.00", 0)),           8, None),
        ("stability borderline: NumCompaniesWorked", int(r["stability"]["Borderline"].get("NumCompaniesWorked > 4.00", 0)), 0, None),
        # what-if (notebook 4.2; Manu's overtime lever must agree with it, his income medians with our data)
        ("warned employees with overtime",      r["overtimeWhatIf"]["warned with overtime"],            52,         None),
        ("below the threshold without overtime", r["overtimeWhatIf"]["below threshold without overtime"], 41,       None),
        ("mean risk before overtime what-if",   r["overtimeWhatIf"]["mean risk before"],                0.64,       2),
        ("mean risk after overtime what-if",    r["overtimeWhatIf"]["mean risk after"],                 0.45,       2),
        ("lever 'Reduce overtime': affected / below threshold",
                                                r["leverEffects"].set_index("lever").loc["Reduce overtime", ["affected", "below threshold"]].tolist(),
                                                                                                        [52, 41],   None),
        ("median income per job level (Manu's app)", r["medianIncomeByLevel"].tolist(),                 [2670, 5340, 9980, 16154, 19232], None),
    ]

    expectedRiskGroups  =   {   # employees, attrition % in the group, attrition % in the rest (notebook 4.3)
        "Overtime"              :   (416, 30.5, 10.4),
        "No stock options"      :   (631, 24.4, 9.9),
        "Travels frequently"    :   (277, 24.9, 14.1),
        "Income 3,000 or less"  :   (395, 28.6, 11.5),
        "First year"            :   (215, 34.9, 12.9),
    }
    for name, (count, rateGroup, rateRest) in expectedRiskGroups.items():
        row             =   r["riskGroupTable"].loc[name]
        checks         +=   [(f"risk group {name}: employees",       int(row["employees"]),      count,      None),
                             (f"risk group {name}: attrition %",     row["attrition % group"],   rateGroup,  1),
                             (f"risk group {name}: rest %",          row["attrition % rest"],    rateRest,   1)]

    return checks


def matches(value, expected, decimals):
    """
    True when `value` rounds to `expected` at `decimals` places, or is exactly equal when decimals is None.
    """
    if decimals is None:
        return value == expected
    return abs(float(value) - expected) <= 0.5 * 10 ** -decimals + 1e-9


def parityCheck(results):
    """
    Compare the results with the notebook. Prints a summary and returns the differences (empty list = all match).
    """
    checks          =   notebookNumbers(results)
    failures        =   [f"{what}: here {value if decimals is None else round(float(value), decimals + 2)}, notebook {expected}"
                         for what, value, expected, decimals in checks if not matches(value, expected, decimals)]

    print(f"\nCheck against the notebook: {len(checks) - len(failures)} of {len(checks)} numbers match")
    for failure in failures:
        print(f"    DIFFERENT  {failure}")

    return failures


# ----- Save, load, out of date? -----
def fingerprint(paths):
    """
    Short hash of the files' contents. Line endings are ignored, so Windows and Mac checkouts give the same hash.
    """
    digest          =   hashlib.sha256()
    for path in paths:
        digest.update(Path(path).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def codeFingerprint():
    return fingerprint([SOURCE_PATH / name for name in PIPELINE_FILES])


def dataFingerprint():
    return fingerprint([DATA_PATH])


def saveArtifacts(results, models, meta):
    """
    Write results.joblib, model.joblib and meta.json to artifacts/.
    """
    ARTIFACTS_PATH.mkdir(exist_ok=True)
    joblib.dump(results, RESULTS_FILE, compress=3)
    joblib.dump(models, MODEL_FILE, compress=3)
    META_FILE.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def loadArtifacts():
    """
    The saved results, models and meta data. Raises FileNotFoundError when prepare.py has not run yet.
    """
    return joblib.load(RESULTS_FILE), joblib.load(MODEL_FILE), json.loads(META_FILE.read_text(encoding="utf-8"))


def outOfDateReasons(meta):
    """
    Why the saved results may not match the current code or data (empty list = up to date).
    """
    reasons         =   []
    if meta["codeFingerprint"] != codeFingerprint():
        reasons.append("the code in src/ changed")
    if meta["dataFingerprint"] != dataFingerprint():
        reasons.append("the data file changed")
    if meta["notebookCheck"] != "passed":
        reasons.append("the check against the notebook was skipped")
    return reasons


# ----- Run from the command line -----
def main():
    parser          =   argparse.ArgumentParser(description="Run the pipeline once and save the results for the dashboard.")
    parser.add_argument("--search", action="store_true",
                        help="also run Manu's random search from notebook 2.5 (about 10 minutes)")
    parser.add_argument("--skip-check", action="store_true",
                        help="save even if numbers differ from the notebook (experiments only; the dashboard then warns)")
    arguments       =   parser.parse_args()

    started             =   time.time()
    results, models     =   runPipeline(runSearch=arguments.search)
    failures            =   parityCheck(results)

    if failures and not arguments.skip_check:
        print("\nNothing saved: the results differ from the notebook. Change the notebook and src/ together,\n"
              "or run with --skip-check for an experiment.")
        sys.exit(1)

    meta            =   {
        "created"           :   datetime.now().isoformat(timespec="seconds"),
        "seconds"           :   round(time.time() - started),
        "notebookCheck"     :   "passed" if not failures else f"skipped ({len(failures)} differences)",
        "parameterSearch"   :   arguments.search,
        "codeFingerprint"   :   codeFingerprint(),
        "dataFingerprint"   :   dataFingerprint(),
        "versions"          :   {"python": sys.version.split()[0]} |
                                {package: version(package) for package in ["scikit-learn", "pandas", "numpy", "lime"]},
    }
    saveArtifacts(results, models, meta)

    sizes           =   ", ".join(f"{path.name} {path.stat().st_size / 1024:.0f} KB" for path in [RESULTS_FILE, MODEL_FILE, META_FILE])
    print(f"\nSaved to {ARTIFACTS_PATH}: {sizes}")


if __name__ == "__main__":
    main()
