import pickle
from enum import Enum
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split, KFold
from sklearn.feature_selection import RFE, f_regression, SelectKBest, chi2
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn                 import metrics
import statsmodels.api       as sm
import numpy                 as np
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)


# Import data into a DataFrame.
def get_data():
    path = "/Users/nataliaarseniuk/PycharmProjects/PythonProject/assignment2/"
    csv = "Credit_Train.csv"
    df = pd.read_csv(path + csv)
    return df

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

from sklearn.model_selection import KFold
def cross_fold_validation(x, y, solver, threshold):
    k_fold = KFold(n_splits=5, shuffle=True)
    acc_list = []
    prec_list = []
    rec_list = []
    f1_list = []

    acc_adj_list = []
    prec_adj_list = []
    rec_adj_list = []
    f1_adj_list = []

    for train_index, test_index in k_fold.split(x):
        x_train, x_test = x.iloc[train_index], x.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

        model = LogisticRegression(
            fit_intercept=True,
            solver=solver,
            C=1,
            max_iter=2000,
        )
        model.fit(x_train, y_train)

        preds = model.predict(x_test)
        probs = model.predict_proba(x_test)[:, 1]
        preds_adj = (probs >= threshold).astype(int)

        acc_list.append(accuracy_score(y_test, preds))
        prec_list.append(precision_score(y_test, preds))
        rec_list.append(recall_score(y_test, preds))
        f1_list.append(f1_score(y_test, preds))

        acc_adj_list.append(accuracy_score(y_test, preds_adj))
        prec_adj_list.append(precision_score(y_test, preds_adj))
        rec_adj_list.append(recall_score(y_test, preds_adj))
        f1_adj_list.append(f1_score(y_test, preds_adj))

    print("=== Cross-fold (default threshold 0.5) ===")
    print(f"Average Accuracy: {np.mean(acc_list):.4f}")
    print(f"Std Accuracy: {np.std(acc_list):.4f}")
    print(f"Average Precision: {np.mean(prec_list):.4f}")
    print(f"Std Precision: {np.std(prec_list):.4f}")
    print(f"Average Recall: {np.mean(rec_list):.4f}")
    print(f"Std Recall: {np.std(rec_list):.4f}")
    print(f"Average F1: {np.mean(f1_list):.4f}")
    print(f"Std F1: {np.std(f1_list):.4f}")

    print(f"\n=== Cross-fold (adjusted threshold {threshold}) ===")
    print(f"Average Accuracy: {np.mean(acc_adj_list):.4f}")
    print(f"Std Accuracy: {np.std(acc_adj_list):.4f}")
    print(f"Average Precision: {np.mean(prec_adj_list):.4f}")
    print(f"Std Precision: {np.std(prec_adj_list):.4f}")
    print(f"Average Recall: {np.mean(rec_adj_list):.4f}")
    print(f"Std Recall: {np.std(rec_adj_list):.4f}")
    print(f"Average F1: {np.mean(f1_adj_list):.4f}")
    print(f"Std F1: {np.std(f1_adj_list):.4f}")


# =========================
# FEATURE SELECTION
# =========================

def chi_squared_feature_selection(x, y, k, print_results):

    selector = SelectKBest(score_func=chi2, k=k)
    selector.fit(x, y)
    cols = selector.get_support(indices=True)
    feature_names = x.columns[cols].tolist()

    if print_results:
        print("\nChi-square scores:")
        print(selector.scores_)
        print(f"Top {k} chi-square features:")
        print(", ".join(feature_names))

    return feature_names

def forward_feature_selection(x, y, k, print_results):

    f_scores, _ = f_regression(x, y)

    features_df = pd.DataFrame({
        "feature": x.columns,
        "f_score": f_scores
    })

    # Sort by F-score descending
    features_df = features_df.sort_values(by="f_score", ascending=False)
    feature_names = features_df["feature"].head(k).tolist()

    if print_results:
        print("\nForward feature selection scores (f_regression):")
        print(features_df)
        print(f"\nTop {k} forward-selected features:")
        print(", ".join(feature_names))

    return feature_names


def rfe_feature_selection(x, y, k, print_results):

    model = LogisticRegression(fit_intercept=True, solver="liblinear", max_iter=2000)
    rfe = RFE(model, n_features_to_select=k, step=1)
    rfe.fit(x, y)

    feature_names = x.columns[rfe.support_].tolist()

    if print_results:
        print("\nRFE rankings:")
        print(rfe.ranking_)
        print(f"\nTop {k} RFE features:")
        print(", ".join(feature_names))

    return feature_names

def display_heatmap(df):
    plt.figure(figsize=(12, 7))

    # Compute correlations only with the target column
    corr = df.corr()[["class"]]  # target = "class"

    sns.heatmap(
        corr,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
    )

    plt.title("Class Correlation Heatmap")
    plt.tight_layout()
    plt.show()



class FeatureSelectionNames(Enum):
    CHI_SQUARED = "chi-squared"
    FORWARD = "forward"
    RFE = "rfe"



def main():
    df = get_data()
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)

    print(df)
    print(df.describe().round(2))
    print(df.info())

    # =========================
    # Imputation
    # =========================
    df = convertNAcellsToNum("credit_amount", df, "median")

    if "checking_status" in df.columns:
        df["checking_status"] = df["checking_status"].fillna("NotExist")

    print(df)
    print(df.describe().round(2))
    print(df.info())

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
        bins=[18, 25, 35, 50, 100],  # [18–25), [25–35), [35–50), [50–100]
        labels=["18-25", "25-35", "35-50", "50+"],
        include_lowest=True,
    )

    # Generate dummy variables for binned features.
    df = pd.concat(
        [
            df,
            pd.get_dummies(
                df[
                    [
                        "age_bin"
                    ]
                ],
                columns=[
                        "age_bin"
                ],
            ).astype(int),
        ],
        axis=1,
    )  # Join dummies with original df

    print("\nAfter imputation and dummy variables:")
    print(df)
    print(df.describe().round(2))
    print(df.info())

    X = df [
        [
            # "checking_status", dummy
            "duration",
            #"credit_history", dummy
            #"purpose", dummy
            # "credit_amount", # imputed
            #"savings_status", dummy
            #"employment", dummy
            "installment_commitment",
            #"personal_status", dummy
            #"other_parties", dummy
            "residence_since",
            #"property_magnitude", dummy
            # "age",
            #"other_payment_plans", dummy
            #"housing", dummy
            "existing_credits",
            #"job", dummy
            "num_dependents",
            #"own_telephone", dummy
            #"foreign_worker", dummy
            "m_credit_amount",
            "imp_credit_amount",
            "checking_status_0<=X<200",
            "checking_status_<0",
            "checking_status_>=200",
            "checking_status_NotExist",
            "checking_status_no checking",
            "credit_history_all paid",
            "credit_history_critical/other existing credit",
            "credit_history_delayed previously",
            "credit_history_existing paid",
            "credit_history_no credits/all paid",
            "purpose_business",
            "purpose_domestic appliance",
            "purpose_education",
            "purpose_furniture/equipment",
            "purpose_new car",
            "purpose_other",
            "purpose_radio/tv",
            "purpose_repairs",
            "purpose_retraining",
            "purpose_used car",
            "savings_status_100<=X<500",
            "savings_status_500<=X<1000",
            "savings_status_<100",
            "savings_status_>=1000",
            "savings_status_no known savings",
            "employment_1<=X<4",
            "employment_4<=X<7",
            "employment_<1",
            "employment_>=7",
            "employment_unemployed",
            "personal_status_female div/dep/mar",
            "personal_status_male div/sep",
            "personal_status_male mar/wid",
            "personal_status_male single",
            "other_parties_co applicant",
            "other_parties_guarantor",
            "other_parties_none",
            "property_magnitude_car",
            "property_magnitude_life insurance",
            "property_magnitude_no known property",
            "property_magnitude_real estate",
            "housing_for free",
            "housing_own",
            "housing_rent",
            "job_high qualif/self emp/mgmt",
            "job_skilled",
            "job_unemp/unskilled non res",
            "job_unskilled resident",
            "own_telephone_none",
            "own_telephone_yes",
            "foreign_worker_no",
            "foreign_worker_yes",
            #"age_bin", binned
            "age_bin_18-25",
            "age_bin_25-35",
            "age_bin_35-50",
            "age_bin_50+",

        ]
    ]

    y = df["class"]

    # =========================
    # Train / test split (85/15)
    # =========================
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        train_size=0.85,
    )

    # =========================
    # Feature selection
    # =========================
    #   FeatureSelectionNames.CHI_SQUARED.value
    #   FeatureSelectionNames.FORWARD.value
    #   FeatureSelectionNames.RFE.value


    feature_selection_name = FeatureSelectionNames.CHI_SQUARED.value

    num_features = 20

    if feature_selection_name == FeatureSelectionNames.CHI_SQUARED.value:
        selected_features = chi_squared_feature_selection(X_train, y_train, num_features, print_results=True)

    elif feature_selection_name == FeatureSelectionNames.FORWARD.value:
        selected_features = forward_feature_selection(X_train, y_train, num_features, print_results=True)

    elif feature_selection_name == FeatureSelectionNames.RFE.value:
        selected_features = rfe_feature_selection(X_train, y_train, num_features, print_results=True)
    else:
        raise ValueError("Select a valid feature selection name")

    print("\nSelected features:")
    print(selected_features)

    X_train_sel = X_train[selected_features]
    X_test_sel = X_test[selected_features]

    #  experimenting
    # x_repeating = df [
    #     [
    #         "duration",
    #         "checking_status_no checking",
    #         "checking_status_<0",
    #         "imp_credit_amount",
    #         "credit_history_all paid",
    #         "credit_history_critical/other existing credit",
    #         "age_bin_18-25",
    #         "property_magnitude_no known property",
    #         "property_magnitude_real estate",
    #         "credit_history_no credits/all paid"
    #     ]
    # ]
    #
    # cross_fold_validation(x_repeating, y, solver="liblinear", threshold=0.4)



    # =========================
    # Cross-fold validation
    # =========================
    print("\nCross fold validation:")
    if feature_selection_name == FeatureSelectionNames.CHI_SQUARED.value:
        cross_fold_validation(X_train_sel, y_train, solver="liblinear", threshold=0.4)

    elif feature_selection_name == FeatureSelectionNames.FORWARD.value:
        cross_fold_validation(X_train_sel, y_train, solver="liblinear", threshold=0.4)

    elif feature_selection_name == FeatureSelectionNames.RFE.value:
        cross_fold_validation(X_train_sel, y_train, solver="sag", threshold=0.4)
    else:
        print("Invalid cross fold")

    # final features selected from CHI-SQUARED
    final_features = [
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

    # ============================
    # Exploratory Data Analysis
    # ============================
    import matplotlib.pyplot as plt
    import seaborn as sns

    # # --- 1. Histograms for each final feature ---
    # for col in final_features:
    #     plt.figure(figsize=(6, 4))
    #     plt.hist(df[col], bins=20, edgecolor="black")
    #     plt.title(f"Histogram of {col}")
    #     plt.xlabel(col)
    #     plt.ylabel("Frequency")
    #     plt.tight_layout()
    #     plt.show()

    # --- 2. Boxplot: imp_credit_amount and duration vs class ---
    # if "imp_credit_amount" in df.columns:
    #     plt.figure(figsize=(6, 4))
    #     df.boxplot(column="imp_credit_amount", by="class")
    #     plt.title("imp_credit_amount vs class")
    #     plt.suptitle("")  # removes unnecessary default title
    #     plt.xlabel("class (0 = bad risk, 1 = good risk)")
    #     plt.ylabel("imp_credit_amount")
    #     plt.tight_layout()
    #     plt.show()

    # if "duration" in df.columns:
    #     plt.figure(figsize=(6, 4))
    #     df.boxplot(column="duration", by="class")
    #     plt.title("duration vs class")
    #     plt.suptitle("")  # removes unnecessary default title
    #     plt.xlabel("class (0 = bad risk, 1 = good risk)")
    #     plt.ylabel("duration")
    #     plt.tight_layout()
    #     plt.show()

    # --- 3. Histogram: imp_credit_amount and duration by class ---
    # if "imp_credit_amount" in df.columns:
    #     plt.figure(figsize=(7, 5))
    #     for cls, color in zip([0, 1], ["red", "green"]):
    #         subset = df[df["class"] == cls]["imp_credit_amount"]
    #         plt.hist(
    #             subset,
    #             bins=20,
    #             alpha=0.5,
    #             label=f"class {cls}",
    #             edgecolor="black",
    #             color=color
    #         )
    #
    #     plt.title("Histogram of imp_credit_amount by Class")
    #     plt.xlabel("imp_credit_amount")
    #     plt.ylabel("Frequency")
    #     plt.legend()
    #     plt.tight_layout()
    #     plt.show()

    # if "duration" in df.columns:
    #     plt.figure(figsize=(7, 5))
    #     for cls, color in zip([0, 1], ["red", "green"]):
    #         subset = df[df["class"] == cls]["duration"]
    #         plt.hist(
    #             subset,
    #             bins=20,
    #             alpha=0.5,
    #             label=f"class {cls}",
    #             edgecolor="black",
    #             color=color
    #         )
    #
    #     plt.title("Histogram of duration by Class")
    #     plt.xlabel("duration")
    #     plt.ylabel("Frequency")
    #     plt.legend()
    #     plt.tight_layout()
    #     plt.show()

    # --- 4. Bar plots for dummy/categorical final features ---
    # categorical_features_for_bars = [
    #     f for f in final_features
    #     if df[f].nunique() == 2  # binary dummy variables only
    # ]
    #
    # for col in categorical_features_for_bars:
    #     means = df.groupby("class")[col].mean()  # proportion of value=1
    #
    #     plt.figure(figsize=(5, 4))
    #     means.plot(kind="bar", edgecolor="black")
    #     plt.title(f"Proportion of {col} = 1 by Class")
    #     plt.xlabel("Class")
    #     plt.ylabel("Proportion")
    #     plt.xticks(rotation=0)
    #     plt.tight_layout()
    #     plt.show()

    # --- 5. Correlation heatmap ---
    # heatmap_df = df[
    #     [
    #         "duration",
    #         "imp_credit_amount",
    #         "checking_status_0<=X<200",
    #         "checking_status_<0",
    #         "checking_status_no checking",
    #         "credit_history_all paid",
    #         "credit_history_critical/other existing credit",
    #         "credit_history_no credits/all paid",
    #         "purpose_education",
    #         "purpose_new car",
    #         "purpose_radio/tv",
    #         "purpose_used car",
    #         "savings_status_<100",
    #         "savings_status_no known savings",
    #         "employment_<1",
    #         "property_magnitude_no known property",
    #         "property_magnitude_real estate",
    #         "housing_for free",
    #         "housing_own",
    #         "age_bin_18-25",
    #         "class",
    #     ]
    # ]
    #
    # display_heatmap(heatmap_df)

    # --------------------------------------------------------------

    X_train_final = X_train[final_features]
    X_test_final = X_test[final_features]

    X_final = X[final_features]

    # cross fold on final features
    print("\nCross fold validation (using final features):")
    cross_fold_validation(X_final, y, solver="liblinear", threshold=0.4)

    # =========================
    # Final Logistic Regression model on final features
    # =========================
    final_model = LogisticRegression(
        fit_intercept=True,
        solver="liblinear",
        C=1,
        max_iter=2000,
    )

    # =========================
    # SMOTE on final features
    # =========================
    smote = SMOTE()
    X_train_final_sm, y_train_final_sm = smote.fit_resample(X_train_final, y_train)
    print("\nAfter SMOTE:")
    print(y_train_final_sm.value_counts())

    final_model.fit(X_train_final_sm, y_train_final_sm)

    y_pred = final_model.predict(X_test_final)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print("\nModel:")
    print(f"Confusion Matrix:\n{cm}")
    print(f"True Positive:\t{tp}")
    print(f"False Positive:\t{fp}")
    print(f"True Negative:\t{tn}")
    print(f"False Negative:\t{fn}")
    print(f"True Positive Rate:\t{tp / (tp + fn)}")
    print(f"False Positive Rate:\t{fp / (fp + tn)}")

    print("\nMetrics :")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
    print(f"F1-score:  {f1_score(y_test, y_pred):.4f}")


    # Save model as pickle file.
    file_handler = open("best_model.pkl", "wb")
    pickle.dump(final_model, file_handler)
    file_handler.close()

    # Load model from pickle file.
    file_handler = open("best_model.pkl", "rb")
    with open("best_model.pkl", "rb") as file_handler:
        loaded_model = pickle.load(file_handler)
        pickle_predictions = loaded_model.predict(X_test_final)
        print(f"\nPickled Predictions:\n{pickle_predictions}")
    file_handler.close()

if __name__ == "__main__":
    main()