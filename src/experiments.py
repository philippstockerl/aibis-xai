from sklearn.model_selection    import RepeatedStratifiedKFold, cross_val_score

from eda        import getCleanData
from model      import encodeData, splitData, trainModels


VARIANTS    =   {
    "current"                   :   [],
    "without StockOptionLevel"  :   ["StockOptionLevel"],
    "without OverTime"          :   ["OverTime"],
}

X, y, _                         =   encodeData(getCleanData())
XTrain, XTest, yTrain, yTest    =   splitData(X, y)
forest                          =   trainModels(XTrain, yTrain)["Random forest"]
folds                           =   RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)

for name, columns in VARIANTS.items():
    scores  =   cross_val_score(forest, XTrain.drop(columns=columns), yTrain, cv=folds, scoring="f1", n_jobs=1)
    print(f"{name:28} F1 {scores.mean():.3f} (+/- {scores.std():.3f})")