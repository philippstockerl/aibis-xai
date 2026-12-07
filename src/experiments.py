from sklearn.model_selection    import RepeatedStratifiedKFold, cross_val_score

from eda        import getCleanData
from model      import buildModels, encodeData, splitData, tuneForest


VARIANTS    =   {
    "current"                   :   [],
    "without StockOptionLevel"  :   ["StockOptionLevel"],
    "without OverTime"          :   ["OverTime"],
}

X, y, _                         =   encodeData(getCleanData())
XTrain, XTest, yTrain, yTest    =   splitData(X, y)
forest                          =   buildModels(tuneForest(XTrain, yTrain).best_params_)["Random forest"]
folds                           =   RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)

# ROC AUC does not depend on a threshold, so the variants are compared without tuning one for each
for name, columns in VARIANTS.items():
    scores  =   cross_val_score(forest, XTrain.drop(columns=columns), yTrain, cv=folds, scoring="roc_auc", n_jobs=1)
    print(f"{name:28} ROC AUC {scores.mean():.3f} (+/- {scores.std():.3f})")
