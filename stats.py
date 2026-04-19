import math

import pandas as pd
from lifelines.statistics import logrank_test, multivariate_logrank_test


def logrank_from_rows(rows, arm_a: str, arm_b: str) -> dict:
    df = pd.DataFrame(rows)

    group_a = df[df["arm"] == arm_a]
    group_b = df[df["arm"] == arm_b]

    if group_a.empty or group_b.empty:
        raise ValueError("Both treatment arms must have at least one row.")

    result = logrank_test(
        durations_A=group_a["time"],
        durations_B=group_b["time"],
        event_observed_A=group_a["event"],
        event_observed_B=group_b["event"],
    )

    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "test_statistic": float(result.test_statistic),
        "p_value": float(result.p_value),
    }


def multigroup_logrank_from_rows(rows) -> dict:
    df = pd.DataFrame(rows)
    df = df.dropna(subset=["arm", "time", "event"])

    arms = sorted(df["arm"].unique())
    if len(arms) < 2:
        raise ValueError("At least two treatment groups are required.")

    result = multivariate_logrank_test(
        event_durations=df["time"],
        groups=df["arm"],
        event_observed=df["event"],
    )

    return {
        "groups": arms,
        "group_count": len(arms),
        "test_statistic": float(result.test_statistic),
        "p_value": float(result.p_value),
    }


def indirect_comparison(log_hr_ab: float, se_ab: float, log_hr_bc: float, se_bc: float) -> dict:
    log_hr_ac = log_hr_ab + log_hr_bc
    se_ac = math.sqrt(se_ab**2 + se_bc**2)
    z_value = log_hr_ac / se_ac
    p_value = math.erfc(abs(z_value) / math.sqrt(2))

    return {
        "log_hr_ac": log_hr_ac,
        "hr_ac": math.exp(log_hr_ac),
        "se_ac": se_ac,
        "ci_95_lower": math.exp(log_hr_ac - 1.96 * se_ac),
        "ci_95_upper": math.exp(log_hr_ac + 1.96 * se_ac),
        "z_value": z_value,
        "p_value": p_value,
    }
