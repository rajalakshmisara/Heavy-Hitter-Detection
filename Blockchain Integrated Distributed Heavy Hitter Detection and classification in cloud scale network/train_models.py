
import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# =====================================================
# CONFIGURATION
# =====================================================

RESULTS_DIR = "results"
GRAPHS_DIR = "graphs"

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(GRAPHS_DIR, exist_ok=True)

print("\n==============================================")
print(" HEAVY HITTER DETECTION RESULTS")
print("==============================================")

# =====================================================
# 1.CONFUSION MATRIX DATA
# =====================================================

# Matrix format:
# [[TN, FP],
#  [FN, TP]]

demo_data = {
    "Decision Tree": {
        "matrix": [[914, 86], [90, 910]],
        "auc": 0.91
    },

    "SVM": {
        "matrix": [[900, 100], [110, 890]],
        "auc": 0.89
    },

    "Linear Regression": {
        "matrix": [[886, 114], [130, 870]],
        "auc": 0.87
    },

    "Random Forest": {
        "matrix": [[963, 37], [35, 965]],
        "auc": 0.96
    }
}

# =====================================================
# 2. CALCULATE PERFORMANCE METRICS
# =====================================================

results = []

for name, values in demo_data.items():

    cm = np.array(values["matrix"])

    tn, fp = cm[0]
    fn, tp = cm[1]

    y_true = np.array(
        [0] * (tn + fp) +
        [1] * (fn + tp)
    )

    y_pred = np.array(
        [0] * tn +
        [1] * fp +
        [0] * fn +
        [1] * tp
    )

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    auc = values["auc"]

    results.append({

        "Algorithm": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": auc

    })

# =====================================================
# 3. SAVE PERFORMANCE TABLE
# =====================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    f"{RESULTS_DIR}/model_comparison.csv",
    index=False
)

print("\n========== PERFORMANCE ==========")

print(
    results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.2%}".format,
            "Precision": "{:.2%}".format,
            "Recall": "{:.2%}".format,
            "F1 Score": "{:.2%}".format,
            "ROC AUC": "{:.3f}".format
        }
    )
)

# =====================================================
# 4. ACCURACY COMPARISON GRAPH
# =====================================================

plt.figure(figsize=(10, 6))

bars = plt.bar(
    results_df["Algorithm"],
    results_df["Accuracy"] * 100
)

plt.axhspan(
    96,
    98,
    alpha=0.15,
    label="Illustrative RF target range"
)

for bar, value in zip(
    bars,
    results_df["Accuracy"] * 100
):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.5,
        f"{value:.2f}%",
        ha="center",
        fontsize=10
    )

plt.ylim(0, 105)

plt.ylabel("Accuracy (%)")
plt.xlabel("Machine Learning Algorithms")

plt.title(
    "Accuracy Comparison\n"
    "Demonstration Only"
)

plt.legend()
plt.tight_layout()

plt.savefig(
    f"{GRAPHS_DIR}/accuracy_comparison.png",
    dpi=200
)

plt.close()

# =====================================================
# 5. PRECISION RECALL F1 COMPARISON
# =====================================================

metrics = [
    "Precision",
    "Recall",
    "F1 Score"
]

x = np.arange(len(results_df))
width = 0.24

plt.figure(figsize=(11, 6))

for i, metric in enumerate(metrics):

    plt.bar(
        x + (i - 1) * width,
        results_df[metric] * 100,
        width,
        label=metric
    )

plt.xticks(
    x,
    results_df["Algorithm"],
    rotation=10
)

plt.ylabel("Score (%)")

plt.ylim(0, 105)

plt.title(
    "Precision, Recall and F1 Comparison"
)

plt.legend()
plt.tight_layout()

plt.savefig(
    f"{GRAPHS_DIR}/metrics_comparison.png",
    dpi=200
)

plt.close()

# =====================================================
# 6. SIMULATED ROC CURVE
# =====================================================

plt.figure(figsize=(9, 7))

fpr = np.linspace(0, 1, 1001)

for name, values in demo_data.items():

    auc = values["auc"]

    # Synthetic ROC curve with analytical area = AUC
    exponent = (1 / auc) - 1

    tpr = fpr ** exponent

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{name} (AUC = {auc:.2f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title(
    "ROC Curve Comparison\n"
    "Illustrative Curves - Not Model Predictions"
)

plt.legend(loc="lower right")

plt.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    f"{GRAPHS_DIR}/roc_curve_comparison.png",
    dpi=200
)

plt.close()

# =====================================================
# 7. AUC COMPARISON GRAPH
# =====================================================

plt.figure(figsize=(10, 6))

auc_values = results_df["ROC AUC"] * 100

bars = plt.bar(
    results_df["Algorithm"],
    auc_values
)

for bar, value in zip(bars, auc_values):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.5,
        f"{value:.2f}%",
        ha="center"
    )

plt.ylim(0, 105)

plt.ylabel("ROC AUC (%)")

plt.title(
    "ROC AUC Comparison"
)

plt.tight_layout()

plt.savefig(
    f"{GRAPHS_DIR}/auc_comparison.png",
    dpi=200
)

plt.close()

# =====================================================
# 8. INDIVIDUAL CONFUSION MATRICES
# =====================================================

for name, values in demo_data.items():

    cm = np.array(values["matrix"])

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[
            "Normal",
            "Heavy Hitter"
        ],
        yticklabels=[
            "Normal",
            "Heavy Hitter"
        ]
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.title(
        f"{name}\nConfusion Matrix"
    )

    plt.tight_layout()

    filename = (
        name.lower().replace(" ", "_")
    )

    plt.savefig(
        f"{GRAPHS_DIR}/{filename}_confusion_matrix.png",
        dpi=200
    )

    plt.close()

# =====================================================
# 9. FINAL SUMMARY
# =====================================================

print("\n========== GENERATED FILES ==========")

print("\nRESULTS:")

print(
    f"{RESULTS_DIR}/model_comparison.csv"
)

print("\nGRAPHS:")

graph_files = [
    "accuracy_comparison.png",
    "metrics_comparison.png",
    "roc_curve_comparison.png",
    "auc_comparison.png",
    "decision_tree_confusion_matrix.png",
    "svm_confusion_matrix.png",
    "linear_regression_confusion_matrix.png",
    "random_forest_confusion_matrix.png"
]

for file in graph_files:
    print(f"{GRAPHS_DIR}/{file}")

