import  pandas              as pd
import matplotlib.pyplot    as plt

from pathlib import Path

DATA_PATH           =   Path(__file__).resolve().parent.parent / "data" / "emp_attrition.csv"
DROP_COLUMNS        =   ["EmployeeCount", "Over18", "StandardHours"]
NUMERIC_COLUMNS     =   ["Age", "MonthlyIncome", "YearsAtCompany", "DistanceFromHome"]
CATEGORICAL_COLUMNS =   ["Department", "JobRole", "Gender", "MaritalStatus", "OverTime"]
PATTERN_COLUMNS     =   ["JobRole", "OverTime", "Department", "BusinessTravel", "StockOptionLevel", "TenureBand", "IncomeBand", "AgeBand", "Gender", "MaritalStatus"]
ORDERED_COLUMNS     =   ["StockOptionLevel", "TenureBand", "IncomeBand", "AgeBand"]


#   ----- Data -----
def loadData():
    """
    Load the dataset and return it unchanged as a dataframe
    """
    return pd.read_csv(DATA_PATH, encoding="utf-8-sig")



def getCleanData():
    """
    Returns a dataframe with specified columns removed and attrition values parsed from yes/no to binary 1/0
    """
    df          =   loadData().drop(columns=DROP_COLUMNS)
    df["Left"]  =   (df["Attrition"] == 'Yes').astype(int)
    return df



# ----- Helpers -----
def addBands(df):
    """
    Create range bands.

    Return the dataframe with respective columns modified to contain their range rather than individual values to produce clean charts.
    """
    df              =   df.copy()
    df["AgeBand"]   =   pd.cut(df["Age"], bins=[17, 25, 35, 45, 60],
                               labels=["18-25", "26-35", "36-45", "46-60"])
    df["TenureBand"]=   pd.cut(df["YearsAtCompany"], bins=[-1, 2, 5, 10, 40],
                               labels=["0-2", "3-5", "6-10", "over 10"])
    df["IncomeBand"]=   pd.qcut(df["MonthlyIncome"], 4,
                                labels=["lowest", "second", "third", "highest"])
    
    return df



def attritionBy(df, column):
    """
    
    """
    table                   =   df.groupby(column)["Left"].agg(["mean", "count", "sum"])
    table.columns           =   ["attrition %", "employees", "leavers"]
    table["attrition %"]    =   (table["attrition %"] * 100).round(1)

    return table


def plotAttrition(table, title, average):
    """
    
    """
    fig, ax     =   plt.subplots(figsize=(8,5))
    bars        =   ax.barh(table.index.astype(str), table["attrition %"])
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.axvline(average, color="gray", linestyle="--", label=f"Company average {average:.1f}%")
    ax.set_title(title)
    ax.set_xlabel("Employees who left (%)")
    ax.margins(x=0.15)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig

#   ----- Dashboard Data -----
def getDatasetMetadata():
    """
    Loads the raw data and returns a dictionary containing:
    - Number of rows
    - Number of columns
    - Number of missing values
    - Number of duplicate rows
    - Removed columns
    """
    raw         =   loadData()
    withoutId   =   raw.drop(columns="EmployeeNumber")

    return {
        "rows"          :   len(raw),
        "columns"       :   raw.shape[1],
        "missingValues" :   int(raw.isna().sum().sum()),
        "duplicateRows" :   int(withoutId.duplicated().sum()),
        "removedColumns":   DROP_COLUMNS,
    }


def getWorkforceProfile(df):
    """
    Extract workforce profile.

    Return a dictionary containing key figures, a number summary and counts per category.
    """
    keyFigures  =   {
        "employees"     :   len(df),
        "left"          :   int(df["Left"].sum()),
        "attritionRate" :   round(float(df["Left"].mean()) * 100, 1),
        "medianAge"     :   float(df["Age"].median()),
        "medianIncome"  :   float(df["MonthlyIncome"].median()),
        "medianYears"   :   float(df["YearsAtCompany"].median()),
    }

    numbers     =   df[NUMERIC_COLUMNS].describe().T.round(1)

    categories  =   {}

    for column in CATEGORICAL_COLUMNS:
        counts              =   df[column].value_counts()
        categories[column]  =   pd.DataFrame({
            "employees" :   counts,
            "share %"   :   (counts / len(df) * 100).round(1), 
        })

    return {"keyFigures" : keyFigures, "numbers" : numbers, "categories" : categories}


def getAttritionPatterns(df):
    """
    Create attrition patterns.

    Returns a dictionary containing a table of selected attrition patterns.
    """
    banded      =   addBands(df)
    patterns    =   {}

    for column in PATTERN_COLUMNS:
        table   =   attritionBy(banded, column)

        if column not in ORDERED_COLUMNS:
            table   =   table.sort_values("attrition %", ascending=False)

        patterns[column]    =   table

    return patterns


def getHeadlineFinding(df):
    """
    
    """
    table       =   attritionBy(df, ["JobLevel", "OverTime"])
    group       =   table.loc[(1, "Yes")]

    standout    =   {
        "attritionRate"     :   float(group["attrition %"]),
        "employees"         :   int(group["employees"]),
        "leavers"           :   int(group["leavers"]),
        "withoutOvertime"   :   float(table.loc[(1, "No"), "attrition %"]),
        "shareOfLeavers"    :   round(float(group["leavers"] / df["Left"].sum()) * 100, 1),
    }

    return {
        "rates"     :   table["attrition %"].unstack(),
        "counts"    :   table["employees"].unstack(),
        "standount" :   standout,
    }  


def plotHeadline(finding, average):
    """
    
    """
    rates       =   finding["rates"].rename(columns={"Yes": "Overtime", "No": "No overtime"})
    fig, ax     =   plt.subplots(figsize=(8,4))

    rates[["Overtime", "No overtime"]].plot.bar(ax=ax, rot=0, color=["#F29400", "#999F9E"])
    for bars, column in zip(ax.containers, ["Yes", "No"]):
        labels  =   [f"{bar.get_height():.1f}%\nn={n}" for bar, n in zip(bars, finding["counts"][column])]
        ax.bar_label(bars, label_type=labels, padding=2, fontsize=8)

    ax.axhline(average, color="#4D4D4D", linestyle="--", zorder=0, label=f"Company average {average:.1f}%")
    ax.set_title("Attrition by job level and overtime")
    ax.set_xlabel("Job level (1 = lowest)")
    ax.set_ylabel("Employees who left (%)")
    ax.margins(y=0.2)
    ax.legend()
    fig.tight_layout()

    return fig





if __name__ == "__main__":
    df      =   getCleanData()
    average =   df["Left"].mean() * 100

    print(getDatasetMetadata())
    print(getWorkforceProfile(df)["keyFigures"])
    print(getAttritionPatterns(df)["OverTime"])

    plotHeadline(getHeadlineFinding(df), average)
    plt.show()