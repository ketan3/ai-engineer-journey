"""Clean fictional customer records and compare churn rates by plan."""

import pandas as pd


def summarize_churn(records):
    # Remove identical rows before counting customers.
    customers = records.drop_duplicates().copy()
    if customers["customer_id"].isna().any() or not customers["customer_id"].is_unique:
        raise ValueError("Each customer needs a unique ID. Review conflicting rows.")

    customers["plan"] = customers["plan"].str.strip().str.title()
    customers["plan"] = customers["plan"].replace("", pd.NA).fillna("Unknown")

    # A missing outcome is different from a customer who stayed.
    known = customers.dropna(subset=["churned"])
    if not known["churned"].isin([0, 1]).all():
        raise ValueError("Expected 0 for stayed or 1 for churned.")

    summary = known.groupby("plan")["churned"].agg(
        customers="size", churned="sum", churn_rate="mean"
    )
    summary["churn_pct"] = (summary.pop("churn_rate") * 100).round(1)
    return summary.sort_values("churn_pct", ascending=False)


if __name__ == "__main__":
    data = pd.DataFrame({
        "customer_id": [1, 2, 2, 3, 4, 5, 6, 7],
        "plan": [" basic ", "Basic", "Basic", "PRO", "Pro", None, "Basic", "pro"],
        "churned": [1, 0, 0, 0, 0, 1, 1, None],
    })
    print(summarize_churn(data))
