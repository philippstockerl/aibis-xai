import matplotlib.pyplot        as plt
import pandas                   as pd

from lime.lime_tabular          import LimeTabularExplainer
from sklearn.inspection         import permutation_importance

from eda                        import getCleanData
from model                      import RANDOM_STATE, getModelResults

MODEL_NAME      =   "Random forest"
FEATURE_COUNT   =   8


# ----- Local explanations (LIME) -----
def selectEmployess(model, XTest, threshold):
    """
    Pick three test employess by risk score: highest, closest to the model's threshold and lowest.

    Returns a dictionary with the row index of each.
    """
    risk    =   pd.Series(model.predict_proba(XTest)[:, 1], index=XTest.index)

    return {
        "High risk"     :   risk.idxmax(),
        "Borderline"    :   (risk - threshold).abs().idxmin(),
        "Low risk"      :   risk.idxmin(),
    }


def buildExplainer(XTrain, categoryNames):
    """
    Create the LIME explainer from the training data.
    """
    columns     =   list(XTrain.columns)

    return LimeTabularExplainer(
        XTrain.to_numpy(),
        feature_names=columns,
        class_names=["Stayed", "Left"],
        categorical_features=[columns.index(name) for name in categoryNames],
        categorical_names={columns.index(name): names for name, names in categoryNames.items()},
        random_state=RANDOM_STATE,
    )




def explainEmployee(explainer, model, employee):
    """
    Explain the prediciton for one employee.

    Returns the most influential factors and how well LIME´s simple model fits (0 to 1).
    """
    def predict(rows):
        return model.predict_proba(pd.DataFrame(rows, columns=employee.index))

    explanation     =   explainer.explain_instance(employee.to_numpy(), predict, num_features=FEATURE_COUNT)
    factors         =   pd.DataFrame(explanation.as_list(), columns=["factor", "weight"])

    return factors, round(float(explanation.score), 2)



def plotExplanation(factors, title):
    """
    Create bar chart of the factors for one employee.
    """
    ordered         =   factors.iloc[::-1]
    colors          =   ["#F29400" if weight > 0 else "#999F9E" for weight in ordered["weight"]]
    fig, ax         =   plt.subplots(figsize=(8,4))

    ax.barh(ordered["factor"], ordered["weight"], color=colors)
    ax.axvline(0, color="#4D4D4D", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("towards staying (grey) | towards leaving (orange)")
    fig.tight_layout()

    return fig


# ----- Global explanation -----
def getGlobalImportance(model, XTest, yTest):
    """
    Permutation importance: shuffle one column at a time and measure how much worse the model gets each time.
    """
    result      =   permutation_importance(model, XTest, yTest, scoring="roc_auc", n_repeats=30, random_state=RANDOM_STATE)
    table       =   pd.DataFrame({"importance": result.importances_mean, "spread": result.importances_std}, index=XTest.columns)

    return table.sort_values("importance", ascending=False)


def plotImportance(table, count=10):
    """
    Create bar chart of the most important columns for the whole model.
    """
    top     =   table.head(count).iloc[::-1]
    fig, ax =   plt.subplots(figsize=(8,5))

    ax.barh(top.index, top["importance"], xerr=top["spread"], color="#F29400")
    ax.set_title("What the model relies on most")
    ax.set_xlabel("Drop in ROC AUC when the column is shuffled")
    fig.tight_layout()

    return fig


# ----- Dashboard Data -----
def getExplanations(results):
    """
    Explain three employees and the model as a whole.

    Returns a dictionary with the employee explanations and the importance table.
    """
    model       =   results["models"][MODEL_NAME]
    XTest       =   results["XTest"]
    explainer   =   buildExplainer(results["XTrain"], results["categoryNames"])
    employees   =   {}

    for label, index in selectEmployess(model, XTest, results["thresholds"][MODEL_NAME]).items():
        factors, fit        =   explainEmployee(explainer, model, XTest.loc[index])
        employees[label]    =   {
            "risk"      :   round(float(model.predict_proba(XTest.loc[[index]])[0, 1]), 2),
            "left"      :   bool(results["yTest"].loc[index]),
            "fit"       :   fit,
            "factors"   :   factors,
        }

    return {
        "employees"     :   employees,
        "importance"    :   getGlobalImportance(model, XTest, results["yTest"]),
    }





if __name__ == "__main__":
    results         =   getModelResults(getCleanData())
    explanations    =   getExplanations(results)

    for label, employee in explanations["employees"].items():
        print(f"\n{label}: risk score {employee['risk']}, actually left: {employee['left']}, {employee ['fit']}")
        print(employee["factors"].round(3).to_string(index=False))
        plotExplanation(employee["factors"], f"{label}: what drives this prediction")

    print(explanations["importance"].head(10).round(3))
    plotImportance(explanations["importance"])
    plt.show()