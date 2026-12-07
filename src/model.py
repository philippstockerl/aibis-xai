import matplotlib.pyplot            as plt
import numpy                        as np
import pandas                       as pd


from scipy.stats                    import randint
from sklearn.model_selection        import RandomizedSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from eda                            import getCleanData
from sklearn.ensemble               import RandomForestClassifier
from sklearn.tree                   import DecisionTreeClassifier
from sklearn.metrics                import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)

EXCLUDE_COLUMNS     =   ["Attrition", "Left"]
TEST_SHARE          =   0.25
RANDOM_STATE        =   42
CV_FOLDS            =   5
SEARCH_ITERATIONS   =   60
PARAM_DISTRIBUTIONS =   {
    "n_estimators"      :   randint(200, 601),
    "max_depth"         :   [3, 4, 5, 6, 8, 10, 12, 15, None],
    "min_samples_leaf"  :   randint(1, 21),
    "min_samples_split" :   randint(2, 31),
    "max_features"      :   ["sqrt", "log2", 0.3, 0.5],
    "class_weight"      :   [None, "balanced", "balanced_subsample"],
    "max_samples"       :   [0.5, 0.6, 0.7, 0.8, 0.9, None],
}
THRESHOLD_GRID      =   np.round(np.arange(0.05, 0.905, 0.01), 2)



# ----- Data -----
def encodeData(df):
    """
    Prepare the model inputs and target.

    Returns X (numbers only), y (0/1) and the category names of each former text column.
    """
    X               =   df.drop(columns=EXCLUDE_COLUMNS)
    categoryNames   =   {}

    for column in X.select_dtypes(exclude="number").columns:
        categories              =   X[column].astype("category")
        categoryNames[column]   =   list(categories.cat.categories)
        X[column]               =   categories.cat.codes

    y               =   df["Left"]

    return X, y, categoryNames


def splitData(X, y):
    """
    Hold back part of the employees for testing, with the same share of leavers in both parts.

    Return XTrain, XTest, yTrain, yTest.
    """
    return train_test_split(X, y, test_size=TEST_SHARE, stratify=y, random_state=RANDOM_STATE)



# ----- Tuning (training data only) -----
def getFolds():
    """
    The 5-fold stratified cross-validation used for every tuning step.
    """
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def tuneForest(XTrain, yTrain):
    """
    Randomized search over the random forest settings.

    Tries SEARCH_ITERATIONS random combinations from PARAM_DISTRIBUTIONS, scores each with 5-fold cross-validation
    and picks the one with the highest mean ROC AUC. Returns the fitted search; its best_params_ are the chosen settings.
    """
    search      =   RandomizedSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
        PARAM_DISTRIBUTIONS,
        n_iter=SEARCH_ITERATIONS,
        scoring="roc_auc",
        cv=getFolds(),
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return search.fit(XTrain, yTrain)


def tuneThreshold(model, XTrain, yTrain):
    """
    Grid search for the risk score above which an employee is flagged as leaving.

    Every training employee gets a risk score from a model that did not see them (out-of-fold). The threshold with
    the highest F1 score on these scores is chosen. Returns the threshold and a table of recall, precision and F1 per threshold.
    """
    risk        =   cross_val_predict(model, XTrain, yTrain, cv=getFolds(), method="predict_proba")[:, 1]
    curve       =   pd.DataFrame([{
        "threshold" :   threshold,
        "recall"    :   recall_score(yTrain, risk >= threshold),
        "precision" :   precision_score(yTrain, risk >= threshold, zero_division=0),
        "f1"        :   f1_score(yTrain, risk >= threshold),
    } for threshold in THRESHOLD_GRID]).set_index("threshold")

    return float(curve["f1"].idxmax()), curve



# ----- Training -----
def buildModels(forestParams):
    """
    Create the untrained baseline and main model.

    Returns a dictionary with the two models.
    """
    tree        =   DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, class_weight="balanced", random_state=RANDOM_STATE)
    forest      =   RandomForestClassifier(**forestParams, random_state=RANDOM_STATE, n_jobs=-1)

    return {"Decision tree" : tree, "Random forest" : forest}


def trainModels(XTrain, yTrain, forestParams):
    """
    Train the baseline and the main model on the training data.

    Returns a dictionary with the two trained models.
    """
    models      =   buildModels(forestParams)

    for model in models.values():
        model.fit(XTrain, yTrain)

    return models



# ----- Evaluation -----

def evaluateModel(model, XTest, yTest, threshold=0.5):
    """
    Score a trained model on employees it has not seen, flagging everyone with a risk score at or above the threshold.

    Returns a dictionary with the scores and the confusion matrix.
    """
    risk        =   model.predict_proba(XTest)[:, 1]
    predicted   =   (risk >= threshold).astype(int)

    return {
        "threshold" :   threshold,
        "accuracy"  :   round(float(accuracy_score(yTest, predicted)), 3),
        "recall"    :   round(float(recall_score(yTest, predicted)), 3),
        "precision" :   round(float(precision_score(yTest, predicted, zero_division=0)), 3),
        "f1"        :   round(float(f1_score(yTest, predicted)), 3),
        "rocAuc"    :   round(float(roc_auc_score(yTest, risk)), 3),
        "matrix"    :   confusion_matrix(yTest, predicted),
    }


def plotConfusionMatrix(matrix, title):
    """
    Generate chart of what the model predicted against what actually happened.
    """
    fig, ax     =   plt.subplots(figsize=(5, 4))
    display     =   ConfusionMatrixDisplay(matrix, display_labels=["Stayed", "Left"])

    display.plot(ax=ax, cmap="Oranges", colorbar=False)
    ax.set_title(title)
    ax.set_xlabel("Model predicted")
    ax.set_ylabel("Actually")
    fig.tight_layout()

    return fig




# ----- Dashboard Data -----
def getModelResults(df):
    """
    Run the whole model pipeline once: split, tune on the training data, train, then test once.

    Returns the trained models, their thresholds and scores, the tuning results and the data that explain.py and app.py need.
    """
    X, y, categoryNames             =   encodeData(df)
    XTrain, XTest, yTrain, yTest    =   splitData(X, y)

    search                          =   tuneForest(XTrain, yTrain)
    forestParams                    =   search.best_params_
    untrained                       =   buildModels(forestParams)
    threshold, thresholdCurve       =   tuneThreshold(untrained["Random forest"], XTrain, yTrain)
    thresholds                      =   {"Decision tree": 0.5, "Random forest": threshold}

    models                          =   trainModels(XTrain, yTrain, forestParams)
    scores                          =   {name: evaluateModel(model, XTest, yTest, thresholds[name]) for name, model in models.items()}

    return {
        "models"            :   models,
        "thresholds"        :   thresholds,
        "scores"            :   scores,
        "forestParams"      :   forestParams,
        "cvRocAuc"          :   round(float(search.best_score_), 3),
        "thresholdCurve"    :   thresholdCurve,
        "categoryNames"     :   categoryNames,
        "XTrain"            :   XTrain,
        "XTest"             :   XTest,
        "yTest"             :   yTest,
    }





if __name__ == "__main__":
    results     =   getModelResults(getCleanData())

    print("Random forest settings (randomized search):", results["forestParams"])
    print("Best cross-validated ROC AUC:", results["cvRocAuc"])
    print("Threshold (max F1, out-of-fold):", results["thresholds"]["Random forest"])
    print("Always ´stayed´: accuracy", round(float(1-results["yTest"].mean()), 3))

    for name, scores in results["scores"].items():
        print(name, {key: value for key, value in scores.items() if key != "matrix"})
        plotConfusionMatrix(scores["matrix"], name)

    plt.show()
