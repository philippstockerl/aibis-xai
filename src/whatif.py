"""What-if calculations for the dashboard: the notebook's overtime what-if (4.2, 1:1) plus the what-if parts of
David's app (one employee, six inputs) and Manu's app (levers, best combination, company policy), rebuilt on our
27-input forest.

Changes are made on readable values (OverTime = "Yes") and coded exactly like the training data before the forest
scores them. The results show how the model reacts, not that a measure works in reality (no causality).
"""
import numpy                        as np
import pandas                       as pd

from functools                      import partial

from data                           import encodeText
from model                          import asProbability
from settings                       import (DECISION_THRESHOLD, MAX_LEVER_STEPS, MIN_LEVER_GAIN, OVERTIME_HOURS,
                                            RANDOM_STATE, SALARY_RAISES, SATISFACTION_TARGET)

SALARY_LEVERS       =   [f"Salary +{amount:,}" for amount in SALARY_RAISES]   # alternatives: at most one per combination


# ----- Model what-if: overtime (notebook 4.2) -----
def overtimeWhatIf(forest, XTest, testWarned, categoryNames):
    """
    Warned test employees with overtime: how many fall to or below the threshold when overtime is set to "No".
    """
    overtimeYes         =   categoryNames["OverTime"].index("Yes")
    overtimeNo          =   categoryNames["OverTime"].index("No")

    warnedWithOvertime  =   XTest[testWarned & (XTest["OverTime"] == overtimeYes).to_numpy()]
    riskBefore          =   forest.predict_proba(warnedWithOvertime)[:, 1]
    riskAfter           =   forest.predict_proba(warnedWithOvertime.assign(OverTime=overtimeNo))[:, 1]

    return {
        "warned with overtime"              :   len(warnedWithOvertime),
        "below threshold without overtime"  :   int((riskAfter <= DECISION_THRESHOLD).sum()),
        "mean risk before"                  :   riskBefore.mean(),
        "mean risk after"                   :   riskAfter.mean(),
    }


# ----- Scoring readable employees -----
def readableEmployees(employees, index, forest):
    """
    The forest's inputs for the rows in `index` (a list), with readable values, in the training column order.
    """
    return employees.loc[index, list(forest.feature_names_in_)]


def toModelInputs(readable, forest, categoryNames):
    """
    Readable employees -> coded model inputs, exactly like the training data (data.encodeText).
    """
    coded           =   encodeText(readable[list(forest.feature_names_in_)], categoryNames)
    assert (coded[list(categoryNames)] >= 0).all().all(), "A text value is not one of the training categories"
    return coded


def riskOf(forest, readable, categoryNames):
    """
    Risk scores of readable employees.
    """
    return forest.predict_proba(toModelInputs(readable, forest, categoryNames))[:, 1]


def dataPartOf(index, XTest):
    """
    "test" if the model never saw this employee, else "training": for a training employee the model knows the
    outcome, so its score is too confident (Manu's warning).
    """
    return "test" if index in XTest.index else "training"


# ----- One employee, six inputs (David's what-if) -----
def employeeWhatIf(forest, calibrator, employees, index, changes, categoryNames):
    """
    Risk score and calibrated chance of leaving before and after changing some inputs of one employee.

    `changes` maps columns to new readable values, e.g. {"OverTime": "No", "MonthlyIncome": 3500}.
    Returns the result and the edited employee as model inputs, for a fresh LIME explanation.
    """
    before                      =   readableEmployees(employees, [index], forest)
    after                       =   before.assign(**changes)
    scoreBefore, scoreAfter     =   riskOf(forest, pd.concat([before, after]), categoryNames)
    chanceBefore, chanceAfter   =   asProbability(calibrator, [scoreBefore, scoreAfter])

    result                      =   {
        "score before"      :   scoreBefore,
        "score after"       :   scoreAfter,
        "chance before"     :   chanceBefore,
        "chance after"      :   chanceAfter,
        "warned before"     :   scoreBefore > DECISION_THRESHOLD,
        "warned after"      :   scoreAfter > DECISION_THRESHOLD,
    }
    return result, toModelInputs(after, forest, categoryNames).iloc[0]


def medianIncomeByLevel(employees):
    """
    Median monthly income per job level (for the promotion lever and the plausibility check).
    """
    return employees.groupby("JobLevel")["MonthlyIncome"].median()


def plausibilityWarnings(row, medianIncome):
    """
    Manu's checks for an edited employee (one readable row): combinations the training data hardly contains make the
    score less reliable.
    """
    warnings        =   []
    level           =   int(row["JobLevel"])
    median          =   medianIncome[level]

    if not 0.5 * median <= row["MonthlyIncome"] <= 2 * median:
        warnings.append(f"A monthly income of {row['MonthlyIncome']:,.0f} is unusual for job level {level} "
                        f"(median {median:,.0f}); the score is less certain for untypical combinations.")
    if row["YearsAtCompany"] > row["TotalWorkingYears"]:
        warnings.append("Years at the company are higher than total working years.")
    if max(row["YearsInCurrentRole"], row["YearsWithCurrManager"], row["YearsSinceLastPromotion"]) > row["YearsAtCompany"]:
        warnings.append("Years in the role, with the manager or since the last promotion are higher than years at the company.")

    return warnings


# ----- Levers: changes the company can make (Manu's levers) -----
def noOvertime(table):
    return table.assign(OverTime="No")


def raiseSalary(table, amount):
    return table.assign(MonthlyIncome=table["MonthlyIncome"] + amount)


def atLeast(table, column, value):
    return table.assign(**{column: np.maximum(table[column], value)})


def lessTravel(table):
    return table.assign(BusinessTravel=table["BusinessTravel"].replace("Travel_Frequently", "Travel_Rarely"))


def promote(table, medianIncome):
    """
    One job level up (at most 5), income at least the median of the new level, role and promotion clocks back to 0.
    """
    level           =   np.minimum(5, table["JobLevel"] + 1)
    return table.assign(JobLevel=level, MonthlyIncome=np.maximum(table["MonthlyIncome"], level.map(medianIncome)),
                        YearsSinceLastPromotion=0, YearsInCurrentRole=0)


def leverCatalogue(medianIncome):
    """
    Manu's ten levers, in his order: name -> (description, who it applies to, the change).
    """
    always          =   lambda table: pd.Series(True, index=table.index)
    target          =   SATISFACTION_TARGET
    levers          =   {"Reduce overtime": ("no overtime any more", lambda table: table["OverTime"] == "Yes", noOvertime)}

    for name, amount in zip(SALARY_LEVERS, SALARY_RAISES):
        levers[name]    =   (f"{amount:,} more per month", always, partial(raiseSalary, amount=amount))

    levers.update({
        "Stock options (level 1)"   :   ("stock option level at least 1",
                                         lambda table: table["StockOptionLevel"] < 1,
                                         partial(atLeast, column="StockOptionLevel", value=1)),
        "Promotion"                 :   ("one job level up, income at least the median of the new level",
                                         lambda table: table["JobLevel"] < 5,
                                         partial(promote, medianIncome=medianIncome)),
        "Better work environment"   :   (f"environment satisfaction at least {target} of 4",
                                         lambda table: table["EnvironmentSatisfaction"] < target,
                                         partial(atLeast, column="EnvironmentSatisfaction", value=target)),
        "Higher job satisfaction"   :   (f"job satisfaction at least {target} of 4",
                                         lambda table: table["JobSatisfaction"] < target,
                                         partial(atLeast, column="JobSatisfaction", value=target)),
        "Better work-life balance"  :   (f"work-life balance at least {target} of 4",
                                         lambda table: table["WorkLifeBalance"] < target,
                                         partial(atLeast, column="WorkLifeBalance", value=target)),
        "Less business travel"      :   ("travel from frequently to rarely",
                                         lambda table: table["BusinessTravel"] == "Travel_Frequently",
                                         lessTravel),
    })
    return levers


def singleLevers(forest, row, categoryNames, levers, threshold=DECISION_THRESHOLD):
    """
    Effect of every lever that applies to one employee (`row`: readable table with one row), lowest risk first.
    """
    before          =   riskOf(forest, row, categoryNames)[0]
    rows            =   []

    for name, (description, appliesTo, change) in levers.items():
        if not appliesTo(row).iloc[0]:
            continue
        after           =   riskOf(forest, change(row), categoryNames)[0]
        rows.append({"lever": name, "description": description, "risk before": before, "risk after": after,
                     "change": after - before, "below threshold": after <= threshold})

    table           =   pd.DataFrame(rows, columns=["lever", "description", "risk before", "risk after", "change", "below threshold"])
    return before, table.sort_values("risk after", kind="stable")


def bestCombination(forest, row, categoryNames, levers, threshold=DECISION_THRESHOLD, maxSteps=MAX_LEVER_STEPS):
    """
    Greedy search: keep adding the lever that lowers the risk most, until the employee is at or below the threshold,
    no lever helps by at least MIN_LEVER_GAIN, or maxSteps levers are chosen. Salary levers are alternatives.

    Returns the chosen levers, the final risk and the path [(step, risk), ...].
    """
    current, chosen =   row.copy(), []
    risk            =   riskOf(forest, current, categoryNames)[0]
    path            =   [("starting point", risk)]
    available       =   {name: lever for name, lever in levers.items() if lever[1](row).iloc[0]}

    for _ in range(maxSteps):
        if risk <= threshold:
            break
        best            =   None
        for name, (_, _, change) in available.items():
            if name in chosen or (name in SALARY_LEVERS and any(lever in SALARY_LEVERS for lever in chosen)):
                continue
            candidate       =   change(current)
            candidateRisk   =   riskOf(forest, candidate, categoryNames)[0]
            if best is None or candidateRisk < best[2]:
                best            =   (name, candidate, candidateRisk)
        if best is None or best[2] >= risk - MIN_LEVER_GAIN:
            break                                               # no lever helps any more
        chosen.append(best[0])
        current, risk   =   best[1], best[2]
        path.append((best[0], risk))

    return chosen, risk, path


def leverEffectsOnGroup(forest, readable, categoryNames, levers, threshold=DECISION_THRESHOLD):
    """
    How each lever changes the risk of a group, e.g. all warned test employees (Manu's lever table).
    """
    before          =   riskOf(forest, readable, categoryNames)
    rows            =   []

    for name, (description, appliesTo, change) in levers.items():
        affected        =   appliesTo(readable).to_numpy()
        if not affected.any():
            continue
        after           =   riskOf(forest, change(readable[affected]), categoryNames)
        rows.append({
            "lever"             :   name,
            "description"       :   description,
            "affected"          :   int(affected.sum()),
            "of"                :   len(readable),
            "risk before"       :   before[affected].mean(),
            "risk after"        :   after.mean(),
            "drop (points)"     :   100 * (before[affected] - after).mean(),
            "below threshold"   :   int((after <= threshold).sum()),
        })

    return pd.DataFrame(rows).sort_values("below threshold", ascending=False, kind="stable")


# ----- Company policy (Manu's what-if for the whole workforce) -----
def applyPolicy(readable, medianIncome, overtimeShare=0.0, overtimeMask=None, raiseAmount=0, stockMin=0,
                environmentMin=1, jobMin=1, workLifeMin=1, reduceTravel=False, promotion=False, share=1.0,
                seed=RANDOM_STATE):
    """
    A package of measures for a workforce (readable table).

    Overtime: stopped for `overtimeShare` of the employees with overtime (optionally only where `overtimeMask` is
    True, e.g. the warned ones). The other measures go to `share` of the workforce. Both selections are random but
    fixed by the seed, so a larger share always contains the smaller one. Each measure only acts where it changes
    something.
    """
    count           =   len(readable)
    rank            =   np.random.default_rng(seed).permutation(count)
    after           =   readable.copy()
    hasOvertime     =   (readable["OverTime"] == "Yes").to_numpy()

    if overtimeMask is not None:
        hasOvertime     =   hasOvertime & np.asarray(overtimeMask, dtype=bool)
    if overtimeShare > 0 and hasOvertime.any():
        order           =   np.flatnonzero(hasOvertime)[np.argsort(rank[hasOvertime])]   # fixed random order among the affected
        stopping        =   order[:int(round(overtimeShare * len(order)))]
        after.iloc[stopping, after.columns.get_loc("OverTime")]  =   "No"

    inPackage       =   rank < int(round(share * count))
    if not inPackage.any():
        return after

    part            =   after[inPackage]
    if promotion:
        part            =   promote(part, medianIncome)
    if raiseAmount:
        part            =   raiseSalary(part, raiseAmount)
    if stockMin:
        part            =   atLeast(part, "StockOptionLevel", stockMin)
    if environmentMin > 1:
        part            =   atLeast(part, "EnvironmentSatisfaction", environmentMin)
    if jobMin > 1:
        part            =   atLeast(part, "JobSatisfaction", jobMin)
    if workLifeMin > 1:
        part            =   atLeast(part, "WorkLifeBalance", workLifeMin)
    if reduceTravel:
        part            =   lessTravel(part)

    return pd.concat([after[~inPackage], part]).loc[readable.index]


def policyEffect(forest, before, after, categoryNames, threshold=DECISION_THRESHOLD):
    """
    Per employee: department, risk score and warning before and after the policy.
    """
    riskBefore      =   riskOf(forest, before, categoryNames)
    riskAfter       =   riskOf(forest, after, categoryNames)

    return pd.DataFrame({
        "Department"        :   before["Department"],
        "risk before"       :   riskBefore,
        "risk after"        :   riskAfter,
        "warned before"     :   riskBefore > threshold,
        "warned after"      :   riskAfter > threshold,
    }, index=before.index)


def policyCosts(before, after, companySize, overtimeHours=OVERTIME_HOURS):
    """
    Extra cost per year (Manu's estimate): higher salaries (raises, promotions) plus new staff at the same hourly pay
    for the overtime hours that stop. Also scaled from the group to the whole company.
    """
    incomeBefore    =   before["MonthlyIncome"].to_numpy(float)
    incomeAfter     =   after["MonthlyIncome"].to_numpy(float)
    stopped         =   (before["OverTime"] == "Yes").to_numpy() & (after["OverTime"] == "No").to_numpy()

    salary          =   float((incomeAfter - incomeBefore).sum() * 12)
    overtime        =   float((incomeBefore[stopped] * 12 * overtimeHours / 40).sum())
    total           =   salary + overtime

    return {"salary": salary, "overtime": overtime, "total": total, "company": total * companySize / len(before)}
