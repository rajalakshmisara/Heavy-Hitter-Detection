
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# ==========================================
# SIMULATED DEMO CONFUSION MATRICES
# Replace these with actual model predictions
# when available.
# ==========================================

confusion_matrices = {
    "Decision Tree": [[914, 86], [90, 910]],
    "SVM": [[900, 100], [110, 890]],
    "Linear Regression": [[886, 114], [130, 870]],
    "Random Forest": [[963, 37], [35, 965]]
}

# ==========================================
# OUTPUT DIRECTORY
# ==========================================

OUTPUT_DIR = "graphs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# COMBINED CONFUSION MATRIX
# ==========================================

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

fig.suptitle(
    "Confusion Matrix Comparison of ML Algorithms",
    fontsize=17,
    fontweight="bold"
)

for ax, (model_name, matrix) in zip(
    axes.flatten(), confusion_matrices.items()
):
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        linewidths=1,
        linecolor="black",
        xticklabels=["Predicted Normal", "Predicted HH"],
        yticklabels=["Actual Normal", "Actual HH"],
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax
    )

    ax.set_title(model_name, fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Labels", fontsize=11)
    ax.set_ylabel("Actual Labels", fontsize=11)

plt.tight_layout(rect=[0, 0, 1, 0.95])

# Save single combined image
output_path = os.path.join(
    OUTPUT_DIR,
    "combined_confusion_matrix.png"
)

plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print("\n======================================")
print("COMBINED CONFUSION MATRIX GENERATED")
print("======================================")
print("Saved Location:", output_path)
