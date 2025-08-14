# train_compare_models.py
import argparse, time, joblib, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, classification_report, confusion_matrix
)
from sklearn.impute import SimpleImputer

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# Optional PCA
from sklearn.decomposition import PCA


def cap_outliers_iqr(df, factor=1.5):
    df = df.copy()
    for col in df.select_dtypes(include=[np.number]).columns:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        df[col] = np.where(df[col] < lower, lower,
                           np.where(df[col] > upper, upper, df[col]))
    return df

def build_preprocessor(numeric_cols, categorical_cols, pca_keep=None):
    # Numeric: impute mean -> scale
    num_steps = [
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
    ]
    if pca_keep is not None:
        num_steps.append(("pca", PCA(n_components=pca_keep)))

    numeric = Pipeline(num_steps)
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    pre = ColumnTransformer([
        ("num", numeric, numeric_cols),
        ("cat", categorical, categorical_cols),
    ])
    return pre

def main(args):
    # 1) Load
    df = pd.read_csv(args.data)

    # 2) Pick/validate target
    target = args.target
    if target is None:
        # Fallback: first object/bool column
        candidates = df.select_dtypes(include=["object", "bool"]).columns.tolist()
        if not candidates:
            raise ValueError("No target provided and no categorical columns found.")
        target = candidates[0]

    if target not in df.columns:
        raise ValueError(f"Target '{target}' not in columns: {list(df.columns)}")

    # 3) Basic cleaning
    df = cap_outliers_iqr(df).drop_duplicates()

    # 4) Split X/y
    X = df.drop(columns=[target])
    y = df[target]

    # 5) Column types
    num_cols = X.select_dtypes(include=["float64", "int64", "float32", "int32"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "bool", "category"]).columns.tolist()

    # 6) Preprocessor (with optional PCA for numeric)
    pre = build_preprocessor(num_cols, cat_cols, pca_keep=args.pca)

    # 7) Train/test
    strat = y if y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=strat
    )

    # 8) Models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Support Vector Machine": SVC(probability=True, random_state=42)
    }
  
    # 9) Train/evaluate
    results = []
    trained = {}

    for name, clf in models.items():
        pipe = Pipeline([("prep", pre), ("model", clf)])
        t0 = time.time()
        pipe.fit(X_train, y_train)
        t_train = time.time() - t0

        y_pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1m = f1_score(y_test, y_pred, average="macro")
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_test, y_pred, average="macro", zero_division=0)

        rocauc = np.nan
        try:
            y_prob = pipe.predict_proba(X_test)
            if y.nunique() > 2:
                rocauc = roc_auc_score(y_test, y_prob, multi_class="ovr")
            else:
                rocauc = roc_auc_score(y_test, y_prob[:, 1])
        except Exception:
            pass

        results.append({
            "Model": name,
            "Accuracy": acc,
            "F1 (macro)": f1m,
            "Precision (macro)": prec,
            "Recall (macro)": rec,
            "ROC-AUC": rocauc,
            "Train Time (s)": t_train,
        })
        trained[name] = pipe

    results_df = pd.DataFrame(results).sort_values(
        by=["F1 (macro)", "Accuracy"], ascending=False
    ).reset_index(drop=True)
    print("\n=== Model Comparison ===")
    print(results_df)

    # 10) Save artifacts
    results_df.to_csv("model_comparison.csv", index=False)
    best_name = results_df.iloc[0]["Model"]
    best_pipe = trained[best_name]
    joblib.dump(best_pipe, f"best_model_{best_name.replace(' ', '_').lower()}.joblib")

    # 11) Classification report + confusion matrix for best model
    y_pred_best = best_pipe.predict(X_test)
    report_txt = classification_report(y_test, y_pred_best)
    with open("classification_report.txt", "w") as f:
        f.write(f"Target: {target}\nBest model: {best_name}\n\n")
        f.write(report_txt)
    print(f"\nBest model: {best_name}")
    print(report_txt)

    # 12) Visuals (no seaborn, one chart per figure, no colors set)
    # Accuracy bar
    plt.figure(figsize=(9, 5))
    plt.bar(results_df["Model"], results_df["Accuracy"])
    plt.title("Accuracy by Model (Test Set)")
    plt.xlabel("Model")
    plt.ylabel("Accuracy")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("accuracy_by_model.png", dpi=150)
    plt.close()

    # F1 macro bar
    plt.figure(figsize=(9, 5))
    plt.bar(results_df["Model"], results_df["F1 (macro)"])
    plt.title("F1 (macro) by Model (Test Set)")
    plt.xlabel("Model")
    plt.ylabel("F1 (macro)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("f1_by_model.png", dpi=150)
    plt.close()

    # Confusion matrix
    labels = sorted(y_test.unique().tolist())
    cm = confusion_matrix(y_test, y_pred_best, labels=labels)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, aspect="auto")
    plt.title(f"Confusion Matrix: {best_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(ticks=range(len(labels)), labels=labels, rotation=45, ha="right")
    plt.yticks(ticks=range(len(labels)), labels=labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()

    print("\nSaved files:")
    print(" - model_comparison.csv")
    print(f" - best_model_{best_name.replace(' ', '_').lower()}.joblib")
    print(" - classification_report.txt")
    print(" - accuracy_by_model.png")
    print(" - f1_by_model.png")
    print(" - confusion_matrix.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to CSV")
    parser.add_argument("--target", type=str, default=None, help="Target/label column")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test split size")
    parser.add_argument("--pca", type=float, default=None,
                        help="Optional PCA n_components (e.g., 0.95 to keep 95% variance)")
    args = parser.parse_args()
    main(args)
