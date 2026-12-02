
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "processed_data"
OUTPUT_DIR = BASE_DIR / "eda_results"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load our actual training data
X_train = pd.read_csv(DATA_DIR / "X_train.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()

# Select numerical features for easy visualization
features = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses"
]

X = X_train[features].copy()

# Train one Decision Tree
tree_model = DecisionTreeClassifier(
    max_depth=6,
    min_samples_leaf=100,
    random_state=42
)

print("Training one Decision Tree using our diabetes dataset...")

tree_model.fit(X, y_train)

# Print actual learned comparison rules
print("\nACTUAL DECISION TREE RULES:\n")

rules = export_text(
    tree_model,
    feature_names=features,
    decimals=2
)

print(rules)

# Display tree diagram
plt.figure(figsize=(32, 18))

plot_tree(
    tree_model,
    feature_names=features,
    class_names=["NO", "<30", ">30"],
    filled=True,
    rounded=True,
    fontsize=8
)

plt.title("Single Decision Tree - Diabetes Readmission Dataset")
plt.tight_layout()

# Save diagram
image_path = OUTPUT_DIR / "single_decision_tree.png"
plt.savefig(image_path, dpi=200, bbox_inches="tight")

plt.show()

print("\nTree depth:", tree_model.get_depth())
print("Number of leaves:", tree_model.get_n_leaves())
print("Tree diagram saved at:", image_path)
