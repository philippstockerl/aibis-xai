"""All settings of the pipeline and the dashboard, copied 1:1 from the final notebook (sections 0, 1.0, 2.0, 3.0, 4.0),
plus the what-if settings of the dashboard (from David's and Manu's apps, not in the notebook).

Change a value here, not in the other modules. If a value that affects the model changes, the notebook must change too:
prepare.py checks the results against the notebook's numbers and stops on any difference.
"""
import numpy                        as np

from pathlib                        import Path
from scipy.stats                    import randint

# ----- Paths -----
PROJECT_ROOT            =   Path(__file__).resolve().parent.parent
DATA_PATH               =   PROJECT_ROOT / "data" / "attrition_dataset.csv"
ARTIFACTS_PATH          =   PROJECT_ROOT / "artifacts"
LOGO_PATH               =   PROJECT_ROOT / "assets" / "Logo_Uni-Passau.png"

# ----- Shared (notebook section 0) -----
RANDOM_STATE            =   42          # one seed for every random step
N_JOBS                  =   -1          # use all processor cores; changes speed, not results

ORANGE                  =   "#F29400"   # University of Passau orange: leaving / risk
GREY                    =   "#999F9E"   # staying / comparison
DARK_GREY               =   "#4D4D4D"   # reference lines and text

# ----- Special columns (notebook 1.0) -----
ID_COLUMN               =   "EmployeeNumber"
TARGET_COLUMN           =   "Attrition"
TARGET_CODING           =   {"Yes": 1, "No": 0, 1: 1, 2: 0}      # data uses Yes/No; kickoff slides use 1 = Yes, 2 = No
SENSITIVE_COLUMNS       =   ["Age", "Gender", "MaritalStatus"]    # described, never used as model inputs
SMALL_GROUP_SIZE        =   70          # below this, one person more or less moves the rate by over 1.4 points

# ----- Inputs and split (notebook 2.0) -----
EXCLUDED_FROM_MODEL     =   [TARGET_COLUMN, "Left"] + SENSITIVE_COLUMNS   # target + sensitive columns: never inputs
TEST_SHARE              =   0.25        # 25% of employees held back for the final test
CV_FOLDS                =   5           # cross-validation folds inside the training data

# ----- Random forest, the main model (notebook 2.0) -----
ONE_HOT_COLUMNS         =   ["BusinessTravel", "Department", "EducationField", "JobRole", "OverTime"]
                                        # the text columns: one-hot inside the forest's pipeline (2.3), so LIME, the
                                        # what-if and the dashboard still work on the 27 readable columns
# Chosen by the random search in 2.5 (SEARCH_SPACE below, 60 draws, 5-fold CV ROC-AUC on the training data only):
# the simplest draw within one standard error of the best (one-standard-error rule)
NUMBER_OF_TREES         =   243         # trees that vote
MAX_DEPTH               =   6           # at most 6 questions from the root to a leaf
MIN_EMPLOYEES_PER_LEAF  =   18          # every end leaf holds at least 18 employees
MIN_EMPLOYEES_PER_SPLIT =   27          # a group is split only if it holds at least 27 employees
COLUMNS_PER_SPLIT       =   "log2"      # each split looks at a random 5 of the 45 one-hot columns, so the trees differ
SAMPLE_PER_TREE         =   0.9         # each tree learns from a random 90% of the training employees
CLASS_WEIGHT            =   "balanced"  # fixed, not searched: a leaver counts about 5x a stayer, because only 16% left;
                                        # this puts the best cut-off near the standard 0.5 (2.7)
DECISION_THRESHOLD      =   0.53        # warn above 0.53: the best F1 on out-of-fold training scores (2.7), not on the test set

# ----- Comparison models (notebook 2.0) -----
TREE_MAX_DEPTH          =   4           # a single tree that is still readable
TREE_MIN_EMPLOYEES_LEAF =   20
LOGREG_MAX_ITERATIONS   =   2000        # enough steps for the solver to finish

# ----- Checks (notebook 2.0) -----
GRID_LEAF_SIZES         =   sorted({1, 2, 5, 10, 20, 40, MIN_EMPLOYEES_PER_LEAF})   # employees per leaf in the small grid (2.5)
GRID_COLUMNS_PER_SPLIT  =   ["sqrt", "log2", 0.3, 0.5]          # columns per split tried: 6, 5, 13 or 22 of the 45 one-hot columns
GRID_TREE_COUNTS        =   sorted({25, 50, 100, 200, 300, 500, 800, NUMBER_OF_TREES})   # forest sizes tried with our other settings
SEARCH_DRAWS            =   60          # random setting combinations tried (only with prepare.py --search, about 10 minutes)
SEARCH_SPACE            =   {           # class weights are fixed (CLASS_WEIGHT), not searched
    "n_estimators"          :   randint(200, 601),
    "max_depth"             :   [3, 4, 5, 6, 8, 10, 12, 15, None],
    "min_samples_leaf"      :   randint(1, 21),
    "min_samples_split"     :   randint(2, 31),
    "max_features"          :   ["sqrt", "log2", 0.3, 0.5],
    "max_samples"           :   [0.5, 0.6, 0.7, 0.8, 0.9, None],
}
THRESHOLD_GRID          =   np.round(np.arange(0.05, 0.91, 0.01), 2)   # thresholds tried in the threshold check
BOOTSTRAP_RESAMPLES     =   2000        # redraws of the test set for the uncertainty ranges
ROBUSTNESS_SEEDS        =   range(6)    # six other random 75/25 splits
CALIBRATION_BINS        =   5           # equal-sized groups for the calibration table

# ----- Cost illustration (notebook 2.0; assumed values, to be confirmed by HR and finance) -----
COST_PER_TALK           =   500         # cost of one retention conversation
COST_PER_LEAVER         =   25_000      # cost of replacing one employee who leaves
SHARE_KEPT_AFTER_TALK   =   0.30        # share of warned leavers who stay after a conversation

# ----- LIME, local (notebook 3.0) -----
CLASS_NAMES             =   ["Stayed", "Left"]
LIME_FACTORS            =   8           # strongest factors shown per employee
LIME_SAMPLES            =   5000        # made-up neighbours LIME creates around each employee (library default)
LIME_SEED               =   RANDOM_STATE
PROFILE_COLUMNS         =   ["JobRole", "Department", "JobLevel", "OverTime", "MonthlyIncome", "StockOptionLevel",
                             "YearsAtCompany", "TotalWorkingYears", "BusinessTravel", "WorkLifeBalance"]

# ----- Global explanations (notebook 3.0) -----
IMPORTANCE_METRIC       =   "roc_auc"   # importance = drop in ROC-AUC when a column is shuffled
IMPORTANCE_REPEATS      =   30          # shuffles per column, to average out luck
NEAR_ZERO_IMPORTANCE    =   0.0005      # a mean drop below this (0.000 or negative at 3 decimals) counts as "about zero"
AVERAGED_LIME_EMPLOYEES =   120         # random test employees for the averaged LIME view
TOP_FACTORS             =   5           # how many top columns we compare across methods
STABILITY_SEEDS         =   range(10)   # LIME reruns with different seeds
PDP_COLUMNS             =   ["StockOptionLevel", "MonthlyIncome", "JobSatisfaction", "JobLevel"]   # the four most important number columns
PDP_GRID_POINTS         =   20

# ----- Risk groups for the recommendations (notebook 4.0) -----
RISK_GROUPS             =   {
    "Overtime"              :   "OverTime == 'Yes'",
    "No stock options"      :   "StockOptionLevel == 0",
    "Travels frequently"    :   "BusinessTravel == 'Travel_Frequently'",
    "Income 3,000 or less"  :   "MonthlyIncome <= 3000",
    "First year"            :   "YearsAtCompany <= 1",
}

# ----- What-if (dashboard only, from David's and Manu's apps) -----
WHATIF_COLUMNS          =   ["OverTime", "StockOptionLevel", "MonthlyIncome", "BusinessTravel", "WorkLifeBalance",
                             "JobSatisfaction"]   # David's six inputs for one employee
SALARY_RAISES           =   [500, 1000, 2000]   # Manu's salary levers, per month
SATISFACTION_TARGET     =   3           # Manu's satisfaction levers lift a score of 1-4 to at least 3
MAX_LEVER_STEPS         =   4           # best combination: at most 4 levers, as in Manu's app
MIN_LEVER_GAIN          =   0.005       # stop adding levers when the next one lowers the score by less than this
OVERTIME_HOURS          =   4           # policy costs: overtime hours per week replaced per person (Manu's default)
