"""Explore a fictional employee dataset and prepare features and a target."""

import pandas as pd


def employees():
    return pd.DataFrame({
        "Name": ["Asha", "Ravi", "Priya", "Neha", "Kabir"],
        "Department": ["IT", "Sales", "IT", "HR", "Sales"],
        "Age": [24, 29, 27, 31, 26],
        "Salary": [40000, 45000, 60000, 55000, 50000],
    })


if __name__ == "__main__":
    df = employees()
    print(df.head(3))
    print(df.tail(2))
    print("Rows and columns", df.shape)
    print(df.columns.tolist())
    print(df.dtypes)

    # One column can be a Series (5,) or a DataFrame (5, 1).
    salary = df["Salary"]
    print(salary.shape, df[["Salary"]].shape)
    print(df[["Name", "Department"]])

    # iloc uses positions, while loc accepts labels and boolean masks.
    print(df.iloc[2])
    print(df.loc[df["Name"] == "Priya", "Salary"].item())
    print(df.iloc[:4, :3])

    print("Mean salary", salary.mean())
    print("Median age", df["Age"].median())
    print("Salary IQR", salary.quantile(0.75) - salary.quantile(0.25))

    # Keep the prediction target out of the input columns.
    X = df.drop(columns=["Salary"])
    y = salary
    print("Feature and target shapes", X.shape, y.shape)
