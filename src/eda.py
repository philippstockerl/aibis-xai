import  pandas              as pd
import matplotlib.pyplot    as plt

from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "emp_attrition.csv"

#   Helper functions
def printSection(title):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def attritionBy(df, column):
    table                   =   df.groupby(column)["Left"].agg(["mean", "count", "sum"])
    table.columns           =   ["attrition %", "employees", "leavers"]
    table["attrition %"]    =   (table["attrition %"] * 100).round(1)

    return table


def printExplorativeDataAnalysis():
    #   Check for missing values
    missingPerColumn    =   df.isna().sum()
    totalMissing        =   missingPerColumn.sum()

    printSection("Missing values")
    print(f"Total amount of missing values in dataset: {totalMissing}")

    #   Check for duplicate values
    duplicateRows       =   df.duplicated().sum()                 #  only flags rows that match in every column
    #df.drop(columns="EmployeeNumber").duplicated().sum()   <- check for duplicate records entered twice under two different employee numbers
    printSection("Duplicate rows")
    print(f"Total amount of duplicate rows in dataset: {duplicateRows}")

    #   
    totalUniquesInColumns     =   df.nunique()
    printSection("Unique column entries")
    print(f"Unique entries in all columns: \n{totalUniquesInColumns}")

    #   Describe workforce
    numericColumns      = ["Age", "MonthlyIncome", "YearsAtCompany", "DistanceFromHome"]
    categoricalColumns  = ["Department", "JobRole", "Gender", "MaritalStatus", "OverTime"]
    printSection("Descriptive statistics for numeric columns")
    print(df[numericColumns].describe().T.round(1).to_string())
    printSection("Categorical columns")
    for column in categoricalColumns:
        counts  = df[column].value_counts()
        percent = df[column].value_counts(normalize=True).mul(100).round(1)
        print(f"\n--- {column} ---")
        print(pd.DataFrame({"employees": counts, "percent": percent}))


def dataPreprocessing():

    #   Load data
    df      =   pd.read_csv(DATA_PATH, encoding="utf-8-sig")

    #   Clean data
        #   Remove useless columns
    df          =   df.drop(columns=["EmployeeCount", "Over18", "StandardHours"])
        #   Turn yes/no into 1/0
    df["Left"]  =   (df["Attrition"] == 'Yes').astype(int)

    return df

def plotAttrition(table, title, average):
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



if __name__ == "__main__":
    printExploration    =   False
    df                  =   dataPreprocessing()
    average             =   df["Left"].mean() * 100
    roles               =   attritionBy(df, "JobRole").sort_values("attrition %")

    if printExploration:
        printExplorativeDataAnalysis()

    #   Print attrition by OverTime
    printSection("Attrition by OverTime")
    print(attritionBy(df, "OverTime"))

    #   Print attrition by AgeBand
    df["AgeBand"] = pd.cut(df["Age"], bins=[17, 25, 35, 45, 60],
                        labels=["18-25", "26-35", "36-45", "46-60"])
    printSection("Attrition by AgeBand")
    print(attritionBy(df, "AgeBand"))

    #   Plot attrition by JobRole
    plotAttrition(roles, "Attrition by job role", average)
    plt.show()