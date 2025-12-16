import pandas as pd
import numpy as np
import pickle

def convertNAcellsToNum(colName, df, measureType):
    # Create two new column names based on original column name.
    indicatorColName = 'm_'   + colName # Tracks whether imputed.
    imputedColName   = 'imp_' + colName # Stores original & imputed data.

    # Get mean or median depending on preference.
    imputedValue = 0
    if(measureType=="median"):
        imputedValue = df[colName].median()
    elif(measureType=="mode"):
        imputedValue = float(df[colName].mode())
    else:
        imputedValue = df[colName].mean()

    # Populate new columns with data.
    imputedColumn  = []
    indictorColumn = []
    for i in range(len(df)):
        isImputed = False

        # mi_OriginalName column stores imputed & original data.
        if(np.isnan(df.loc[i][colName])):
            isImputed = True
            imputedColumn.append(imputedValue)
        else:
            imputedColumn.append(df.loc[i][colName])

        # mi_OriginalName column tracks if is imputed (1) or not (0).
        if(isImputed):
            indictorColumn.append(1)
        else:
            indictorColumn.append(0)

    # Append new columns to dataframe but always keep original column.
    df[indicatorColName] = indictorColumn
    df[imputedColName]   = imputedColumn
    return df


def load_and_prepare_data(df):
    # =========================
    # Imputation
    # =========================
    if "credit_amount" in df.columns:
        df = convertNAcellsToNum("credit_amount", df, "median")

    if "checking_status" in df.columns:
        df["checking_status"] = df["checking_status"].fillna("NotExist")

    # =========================
    # Dummies
    # =========================
    df = pd.concat(
        [
            df,
            pd.get_dummies(
                df[
                    [
                        "checking_status",
                        "credit_history",
                        "purpose",
                        "savings_status",
                        "employment",
                        "personal_status",
                        "other_parties",
                        "property_magnitude",
                        "other_payment_plans",
                        "housing",
                        "job",
                        "own_telephone",
                        "foreign_worker",
                    ]
                ],
                columns=[
                    "checking_status",
                    "credit_history",
                    "purpose",
                    "savings_status",
                    "employment",
                    "personal_status",
                    "other_parties",
                    "property_magnitude",
                    "other_payment_plans",
                    "housing",
                    "job",
                    "own_telephone",
                    "foreign_worker",
                ],
            ).astype(int),
        ],
        axis=1,
    )

    # =========================
    # Bins
    # =========================
    df["age_bin"] = pd.cut(
        df["age"],
        bins=[18, 25, 35, 50, 100],
        labels=["18-25", "25-35", "35-50", "50+"],
        include_lowest=True,
    )

    # Dummy variables for binned features.
    df = pd.concat(
        [
             df,
             pd.get_dummies(
                df[["age_bin"]],
                columns=["age_bin"],
            ).astype(int),
        ],
        axis=1,
    )

    # =========================
    # final features from CHI-SQUARED
    # =========================
    selected_features = [
        "duration",
        "imp_credit_amount",
        "checking_status_0<=X<200",
        "checking_status_<0",
        "checking_status_no checking",
        "credit_history_all paid",
        "credit_history_critical/other existing credit",
        "credit_history_no credits/all paid",
        "purpose_education",
        "purpose_new car",
        "purpose_radio/tv",
        "purpose_used car",
        "savings_status_<100",
        "savings_status_no known savings",
        "employment_<1",
        "property_magnitude_no known property",
        "property_magnitude_real estate",
        "housing_for free",
        "housing_own",
        "age_bin_18-25",
    ]

    for col in selected_features:
        if col not in df.columns:
            df[col] = 0

    # Return only the columns used by the model
    X_test = df[selected_features].copy()
    return X_test


def main():
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)

    try:

        test_csv = "Credit_Mystery.csv"
        df_test = pd.read_csv(test_csv)

        X_test = load_and_prepare_data(df_test)

        # Load the trained model
        with open("best_model.pkl", "rb") as f:
            model = pickle.load(f)

        # predictions
        predictions = model.predict(X_test)
        print(f"Predictions:\n{predictions}")

        df_predictions = pd.DataFrame(predictions, columns=["class"])
        df_predictions.to_csv("Predictions.csv", index=False, header=True)
        print("\nSaved predictions to Predictions.csv")

    except Exception as e:
        print("Error during production run:", e)


if __name__ == "__main__":
    main()