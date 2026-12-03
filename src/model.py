import matplotlib.pyplot            as plt


from sklearn.model_selection        import train_test_split
from eda                            import getCleanData
from sklearn.ensemble               import RandomForestClassifier
from sklearn.tree                   import DecisionTreeClassifier
from sklearn.metrics                import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)

EXCLUDE_COLUMNS     =   ["Attrition", "Left", "EmployeeNumber", "Gender", "Age", "MaritalStatus"]
TEST_SHARE          =   0.25
RANDOM_STATE        =   42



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


def trainModels(XTrain, yTrain):
    """
    Train the baseline and the main model on the training data.

    Returns a dicitonary with the two trained models.
    """
    tree        =   DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, class_weight="balanced", random_state=RANDOM_STATE)
    forest      =   RandomForestClassifier(n_estimators=300, min_samples_leaf=10, class_weight="balanced", random_state=RANDOM_STATE)

    tree.fit(XTrain, yTrain)
    forest.fit(XTrain, yTrain)

    return {"Decision tree" : tree, "Random forest" : forest}



# ----- Evaluation -----

def evaluateModel(model, XTest, yTest):
    """
    Score a trained model on employees it has not seen.

    Returns a dictionary with the scores and the confusion matrix.
    """
    predicted   =   model.predict(XTest)
    risk        =   model.predict_proba(XTest)[:, 1]

    return {
        "accuracy"  :   round(float(accuracy_score(yTest, predicted)), 3),
        "recall"    :   round(float(recall_score(yTest, predicted)), 3),
        "precision" :   round(float(precision_score(yTest, predicted)), 3),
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
    Run the whole model pipeline once.

    Returns the trained model, their scores and the data that explain.py and app.py need.
    """
    X, y, categoryNames             =   encodeData(df)
    XTrain, XTest, yTrain, yTest    =   splitData(X, y)
    models                          =   trainModels(XTrain, yTrain)
    scores                          =   {name: evaluateModel(model, XTest, yTest) for name, model in models.items()}

    return {
        "models"        :   models,
        "scores"        :   scores,
        "categoryNames" :   categoryNames,
        "XTrain"        :   XTrain,
        "XTest"         :   XTest,
        "yTest"         :   yTest,
    }





if __name__ == "__main__":
    results     =   getModelResults(getCleanData())

    print("Always ´stayed´: accuracy", round(float(1-results["yTest"].mean()), 3))

    for name, scores in results["scores"].items():
        print(name, {key: value for key, value in scores.items() if key != "matrix"})
        plotConfusionMatrix(scores["matrix"], name)

    plt.show()