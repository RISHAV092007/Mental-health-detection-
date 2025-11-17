import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# --------------------------
# STEP 0: Locate dataset
# --------------------------
def locate_dataset():
    # Try common locations:
    candidates = []
    # 1) /mnt/data (useful in hosted environment)
    candidates.append("/mnt/data/survey (1).csv.xlsx")
    candidates.append("/mnt/data/survey (1).csv")
    candidates.append("/mnt/data/survey.csv")
    # 2) same folder as script
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        script_dir = os.getcwd()
    candidates.append(os.path.join(script_dir, "survey (1).csv.xlsx"))
    candidates.append(os.path.join(script_dir, "survey (1).csv"))
    candidates.append(os.path.join(script_dir, "survey.csv"))
    # 3) desktop common (Windows)
    home = os.path.expanduser("~")
    candidates.append(os.path.join(home, "OneDrive", "Desktop", "survey (1).csv"))
    candidates.append(os.path.join(home, "OneDrive", "Desktop", "survey (1).csv.xlsx"))
    # prioritize actual existing file
    for p in candidates:
        if p and os.path.exists(p):
            return p
    # fallback: search current dir for files that look like survey
    for fname in os.listdir(script_dir):
        if "survey" in fname.lower() and (fname.lower().endswith(".csv") or fname.lower().endswith(".xlsx")):
            return os.path.join(script_dir, fname)
    return None

DATA_PATH = locate_dataset()
if DATA_PATH is None:
    raise FileNotFoundError("❌ Dataset not found. Place 'survey (1).csv.xlsx' or 'survey (1).csv' in /mnt/data or the script folder.")

print(f"[INFO] Loading dataset: {DATA_PATH}")

# --------------------------
# STEP 1: Load Dataset
# --------------------------
if DATA_PATH.lower().endswith(".xlsx") or DATA_PATH.lower().endswith(".xls"):
    df = pd.read_excel(DATA_PATH)
else:
    df = pd.read_csv(DATA_PATH)

print(f"[INFO] Shape: {df.shape}")
print(f"[INFO] Columns: {list(df.columns)}")

# --------------------------
# STEP 2: Clean Dataset
# --------------------------
# Drop common useless columns if present
drop_cols = ["Unnamed: 0", "id", "ID", "geolocation", "location", "timestamp", "Timestamp"]
present_drop = [c for c in drop_cols if c in df.columns]
if present_drop:
    df = df.drop(columns=present_drop)
    print(f"[INFO] Dropped columns: {present_drop}")

# Strip whitespace from column names
df.columns = [c.strip() if isinstance(c, str) else c for c in df.columns]

# --------------------------
# STEP 3: Detect/Create Target
# --------------------------
target_col = None
for col in df.columns:
    if isinstance(col, str) and col.lower() in ["mental_health", "mentalhealth", "label", "diagnosis", "target", "class", "outcome", "stress_label", "depressed", "depression"]:
        target_col = col
        break

if target_col is None:
    # Heuristic: choose object cols with small unique values (likely target) or numeric with <=6 unique
    for col in df.columns:
        if df[col].dtype == object and df[col].nunique() <= 6:
            target_col = col
            break
    if target_col is None:
        for col in df.select_dtypes(include=[np.number]).columns:
            if df[col].nunique() <= 6:
                target_col = col
                break

if target_col is None:
    print("[INFO] No target found. Creating synthetic binary target from numeric columns (median split).")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) == 0:
        raise ValueError("No numeric columns available to create a synthetic target. Please provide a labeled dataset.")
    df["SyntheticTarget"] = (df[numeric_cols].mean(axis=1) > df[numeric_cols].mean().mean()).astype(int)
    target_col = "SyntheticTarget"

print(f"[INFO] ✅ Target column used: {target_col}")
print(df[target_col].value_counts(dropna=False))

# --------------------------
# STEP 4: Encode & Clean
# --------------------------
# Convert object columns to numeric via LabelEncoder (skip target)
label_encoders = {}
for col in df.select_dtypes(include=["object", "category"]).columns:
    if col == target_col:
        continue
    le = LabelEncoder()
    df[col] = df[col].astype(str).fillna("NAN_MISSING")
    try:
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le
    except Exception:
        # fallback: map unique to integer
        df[col] = df[col].map({v: i for i, v in enumerate(df[col].unique())}).fillna(-1).astype(int)

# Drop rows with NA in target
df = df[~df[target_col].isna()].copy()

# Fill remaining missing numeric values with median
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
imp = SimpleImputer(strategy="median")
df[num_cols] = imp.fit_transform(df[num_cols])

print(f"[INFO] Shape after cleaning: {df.shape}")

# --------------------------
# STEP 5: Split Features/Target
# --------------------------
X = df.drop(columns=[target_col])
y = df[target_col].copy()

# If target is object, encode it
if y.dtype == object:
    y = LabelEncoder().fit_transform(y.astype(str))

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y))>1 else None)

# --------------------------
# STEP 6: Train Model (Improved Parameters)
# --------------------------
print("[INFO] Training Random Forest model...")
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    min_samples_split=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# --------------------------
# STEP 7: Evaluation Report
# --------------------------
acc = accuracy_score(y_test, y_pred)
print("\n✅ MODEL EVALUATION REPORT")
print(classification_report(y_test, y_pred, zero_division=0))
print(f"Overall Accuracy: {acc:.3f}")

# --------------------------
# STEP 8: Feature Importance Graph
# --------------------------
feature_importances = pd.Series(model.feature_importances_, index=X.columns)
top_features = feature_importances.sort_values(ascending=False).head(12)

plt.figure(figsize=(10, 6))
sns.barplot(
    x=top_features.values,
    y=top_features.index,
    palette="coolwarm",
    orient="h"
)
plt.title("Top 12 Important Features in Mental Health Prediction", fontsize=14)
plt.xlabel("Feature Importance Score")
plt.ylabel("Feature Name")
plt.tight_layout()
plt.show()

# --------------------------
# STEP 9: Confusion Matrix
# --------------------------
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.title("Confusion Matrix - Mental Health Classification", fontsize=14)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# --------------------------
# STEP 10: Correlation Heatmap
# --------------------------
corr = pd.DataFrame(X, columns=X.columns).corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, cmap="coolwarm", center=0)
plt.title("Feature Correlation Heatmap", fontsize=14)
plt.tight_layout()
plt.show()

# --------------------------
# STEP 11: Target Distribution Plot
# --------------------------
if target_col != "SyntheticTarget":
    plt.figure(figsize=(7, 5))
    df[target_col].value_counts().plot(kind="bar", color="skyblue", edgecolor="black")
    plt.title("Target Distribution", fontsize=14)
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()
else:
    plt.figure(figsize=(5, 5))
    df[target_col].value_counts().plot(kind="pie", autopct="%1.1f%%", startangle=90, colors=["#ff9999", "#66b3ff"])
    plt.title("Synthetic Target Distribution", fontsize=14)
    plt.ylabel("")
    plt.tight_layout()
    plt.show()

# --------------------------
# STEP 12: SHAP Explainability
# --------------------------
print("[INFO] Generating SHAP explainability plots...")
explainer = shap.TreeExplainer(model)
# shap_values may be list for multiclass or array for binary
shap_values = explainer.shap_values(X_test)

# Global SHAP summary plot
plt.title("SHAP Summary Plot - Feature Impact")
if isinstance(shap_values, list):
    # pick class 1 if binary else show first non-zero class
    cls_idx = 1 if len(shap_values) > 1 else 0
    shap.summary_plot(shap_values[cls_idx], X_test, feature_names=X.columns, show=True)
else:
    shap.summary_plot(shap_values, X_test, feature_names=X.columns, show=True)

# Local SHAP explanation (waterfall for a single sample)
try:
    # Choose first sample in test
    sample_idx = 0
    if isinstance(shap_values, list):
        sv = shap_values[1][sample_idx] if len(shap_values) > 1 else shap_values[0][sample_idx]
        base = explainer.expected_value[1] if len(explainer.expected_value) > 1 else explainer.expected_value
    else:
        sv = shap_values[sample_idx]
        base = explainer.expected_value
    print("[INFO] Showing SHAP waterfall (local explanation) for one test sample...")
    shap.plots._waterfall.waterfall_legacy(base, sv, feature_names=X.columns)
except Exception as e:
    print("[WARN] Could not render waterfall in this environment:", e)

# --------------------------
# STEP 13: Accuracy Visualization
# --------------------------
plt.figure(figsize=(5, 4))
plt.bar(["Model Accuracy"], [acc], color="#f4a261")
plt.ylim(0, 1)
plt.title("Overall Model Accuracy", fontsize=13)
plt.ylabel("Accuracy Score")
plt.tight_layout()
plt.show()

# --------------------------
# STEP 14: Summary Report
# --------------------------
print("\n📊 AI-Driven Mental Health Analysis Summary:")
print(f"• Dataset size after cleaning: {df.shape}")
print(f"• Model accuracy: {acc:.3f}")
print(f"• Target variable: {target_col}")
print(f"• Top predictive features: {list(top_features.index[:5])}")
print("• Visuals generated: feature importance, confusion matrix, correlation, SHAP, distribution, accuracy")
print("\n🌟 All graphs & explainability completed successfully! 🌟")
