"""
Hybrid Cyber-Physical Intrusion Detection on TON_IoT
====================================================

Run in VS Code: open this file and click the "Run Python File" button (top right),
or in the terminal:   python hybrid_ids.py

Data layout (next to this file):
    data/Train_Test_Network.csv
    data/telemetry/Train_Test_IoT_*.csv

All tables are printed in the terminal; all plots are saved to the "results" folder.
"""

import os
import sys
import glob
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------------------
# 0. Configuration
# --------------------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent          # works whatever folder VS Code has open
DATA_DIR = BASE_DIR / "data"
NETWORK_CSV = DATA_DIR / "Train_Test_Network.csv"
TELEMETRY_DIR = DATA_DIR / "telemetry"
RESULTS_DIR = BASE_DIR / "results"

RANDOM_STATE = 42
SUBSAMPLE = 30000          # training rows for the slow models (KNN, Linear SVM)
MAX_ROWS = None            # e.g. 100000 for a quick test run on a slow laptop; None = all rows
SHAP_SAMPLES = 500         # test rows explained by SHAP
SHOW_PLOTS = False         # True = also open each plot in a window (close it to continue)


# --------------------------------------------------------------------------------------
# 1. Check that everything needed is installed and the data is in place
# --------------------------------------------------------------------------------------
def check_setup():
    print(f"Python: {sys.version.split()[0]}  ({sys.executable})")
    if sys.version_info < (3, 9):
        sys.exit("ERROR: Python 3.9 or newer is required.")

    required = {"numpy": "numpy", "pandas": "pandas", "matplotlib": "matplotlib",
                "seaborn": "seaborn", "sklearn": "scikit-learn", "xgboost": "xgboost"}
    missing = []
    for module, package in required.items():
        try:
            __import__(module)
        except ImportError:
            missing.append(package)
    if missing:
        sys.exit("ERROR: missing packages: " + ", ".join(missing) +
                 f"\nInstall them with:\n  \"{sys.executable}\" -m pip install " + " ".join(missing))

    if not NETWORK_CSV.exists():
        sys.exit(f"ERROR: network file not found:\n  {NETWORK_CSV}\n"
                 "Download the TON_IoT Train_Test datasets and put Train_Test_Network.csv there.")
    if not glob.glob(str(TELEMETRY_DIR / "*.csv")):
        sys.exit(f"ERROR: no telemetry CSV files found in:\n  {TELEMETRY_DIR}\n"
                 "Put the Train_Test_IoT_*.csv files there.")
    RESULTS_DIR.mkdir(exist_ok=True)
    print("Setup OK\n")


check_setup()

import numpy as np
import pandas as pd
import matplotlib
if not SHOW_PLOTS:
    matplotlib.use("Agg")      # save plots to files without opening windows
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report, roc_curve)
from xgboost import XGBClassifier

sns.set_style("whitegrid")
pd.set_option("display.width", 160)


def save_plot(name):
    path = RESULTS_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"  [plot saved] {path}")
    if SHOW_PLOTS:
        plt.show()
    plt.close()


def section(title):
    print("\n" + "=" * 80 + f"\n{title}\n" + "=" * 80)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
BOOL_MAP = {"true": 1, "false": 0}


def to_numeric_frame(frame):
    """Turn every column into numbers: '-' / blanks -> missing, true/false -> 1/0,
    mostly-numeric columns -> numbers (missing = 0), other text -> label codes."""
    frame = frame.copy()
    for c in frame.columns:
        s = frame[c]
        if s.dtype == object:
            s = s.astype(str).str.strip()
            s = s.replace({"-": np.nan, "": np.nan, "nan": np.nan})
            s = s.apply(lambda v: BOOL_MAP.get(v.lower(), v) if isinstance(v, str) else v)
        conv = pd.to_numeric(s, errors="coerce")
        if conv.notna().mean() > 0.5 or s.notna().sum() == 0:
            frame[c] = conv.fillna(0)
        else:
            frame[c] = LabelEncoder().fit_transform(s.fillna("missing").astype(str))
    return frame.astype(float)


def scores(y_true, y_pred, y_score=None):
    out = {"Accuracy": accuracy_score(y_true, y_pred),
           "Precision": precision_score(y_true, y_pred, zero_division=0),
           "Recall": recall_score(y_true, y_pred, zero_division=0),
           "F1": f1_score(y_true, y_pred, zero_division=0)}
    if y_score is not None:
        out["AUC"] = roc_auc_score(y_true, y_score)
    return out


def positive_score(model, data):
    """Attack-class probability (or decision score) for ROC/AUC."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(data)[:, 1]
    return model.decision_function(data)


def read_csv(path):
    d = pd.read_csv(path, low_memory=False)
    d.columns = d.columns.str.strip()
    if "label" not in d.columns:
        sys.exit(f"ERROR: {path} has no 'label' column. Is this a TON_IoT Train_Test file?")
    if MAX_ROWS and len(d) > MAX_ROWS:
        d = d.sample(MAX_ROWS, random_state=RANDOM_STATE)
    return d


def stratify_or_none(labels):
    return labels if labels.value_counts().min() >= 2 else None


# --------------------------------------------------------------------------------------
# 2-3. Cyber layer: load and inspect
# --------------------------------------------------------------------------------------
section("STEP 1-3: Network (cyber) dataset")
df = read_csv(NETWORK_CSV)
print("Network dataset shape:", df.shape)
print("\nLabel counts (1=attack, 0=normal):\n", df["label"].value_counts().to_string())
if "type" in df.columns:
    print("\nAttack types:\n", df["type"].value_counts().to_string())
    plt.figure(figsize=(9, 4))
    order = df["type"].value_counts().index
    sns.countplot(x="type", data=df, order=order, color="#2C6DB5")
    plt.xticks(rotation=45, ha="right")
    plt.title("TON_IoT Network: Attack-Type Distribution")
    plt.xlabel("Class"); plt.ylabel("Records")
    save_plot("01_attack_distribution.png")

# --------------------------------------------------------------------------------------
# 4. Cyber layer: pre-processing (ts / IPs removed to avoid data leakage)
# --------------------------------------------------------------------------------------
section("STEP 4: Cyber-layer pre-processing")
y = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
LEAKY_NET = ["label", "type", "ts", "src_ip", "dst_ip"]
X = to_numeric_frame(df.drop(columns=[c for c in LEAKY_NET if c in df.columns]))
print("Feature matrix after preprocessing:", X.shape)

# --------------------------------------------------------------------------------------
# 5. Cyber layer: train and evaluate four models
# --------------------------------------------------------------------------------------
section("STEP 5: Train and evaluate cyber-layer models")
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, stratify=stratify_or_none(y),
                                      random_state=RANDOM_STATE)
Xtr_sub = Xtr.sample(min(SUBSAMPLE, len(Xtr)), random_state=1)
ytr_sub = ytr.loc[Xtr_sub.index]

results, models = {}, {}


def evaluate(name, model, sub=False):
    tr_x, tr_y = (Xtr_sub, ytr_sub) if sub else (Xtr, ytr)
    print(f"Training {name} ...", flush=True)
    t0 = time.time(); model.fit(tr_x, tr_y); ft = time.time() - t0
    t1 = time.time(); pred = model.predict(Xte); it = time.time() - t1
    r = scores(yte, pred, positive_score(model, Xte))
    r.update({"Train(s)": round(ft, 1), "Infer(s)": round(it, 2)})
    results[name], models[name] = r, model
    print(f"  {name:13s} Acc={r['Accuracy']:.4f} Prec={r['Precision']:.4f} Rec={r['Recall']:.4f} "
          f"F1={r['F1']:.4f} AUC={r['AUC']:.4f} (train {ft:.1f}s)")
    return model


rf = evaluate("RandomForest", RandomForestClassifier(n_estimators=150, n_jobs=-1,
                                                     random_state=RANDOM_STATE))
xgb = evaluate("XGBoost", XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1,
                                        eval_metric="logloss", n_jobs=-1,
                                        random_state=RANDOM_STATE))
knn = evaluate("KNN", make_pipeline(StandardScaler(),
                                    KNeighborsClassifier(n_neighbors=5, n_jobs=-1)), sub=True)
svm = evaluate("LinearSVM", make_pipeline(StandardScaler(),
                                          LinearSVC(random_state=RANDOM_STATE, max_iter=5000)),
               sub=True)

summary = pd.DataFrame(results).T
print("\nSummary table:\n", summary.round(4).to_string())
summary.round(4).to_csv(RESULTS_DIR / "cyber_model_results.csv")

# --------------------------------------------------------------------------------------
# 6. Confusion matrix of the best cyber model
# --------------------------------------------------------------------------------------
section("STEP 6: Best cyber model")
best_name = summary["F1"].idxmax()
best = models[best_name]
pred = best.predict(Xte)
print("Best cyber model (by F1):", best_name)
print(classification_report(yte, pred, target_names=["Normal", "Attack"], digits=4))

plt.figure(figsize=(4.5, 4))
sns.heatmap(confusion_matrix(yte, pred), annot=True, fmt="d", cmap="Blues",
            xticklabels=["Normal", "Attack"], yticklabels=["Normal", "Attack"])
plt.title(f"Confusion Matrix - {best_name}"); plt.ylabel("Actual"); plt.xlabel("Predicted")
save_plot("02_confusion_matrix.png")

# --------------------------------------------------------------------------------------
# 7. ROC curves
# --------------------------------------------------------------------------------------
section("STEP 7: ROC curves")
plt.figure(figsize=(5.5, 4.5))
for name, m in models.items():
    s = positive_score(m, Xte)
    fpr, tpr, _ = roc_curve(yte, s)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(yte, s):.3f})",
             lw=2 if name == best_name else 1)
plt.plot([0, 1], [0, 1], "--", color="grey")
plt.title("ROC Curves - Cyber Models")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.legend(loc="lower right")
save_plot("03_roc_curves.png")

# --------------------------------------------------------------------------------------
# 8. Physical layer: load and merge telemetry files
# --------------------------------------------------------------------------------------
section("STEP 8: Physical (telemetry) datasets")
frames = []
for f in sorted(glob.glob(str(TELEMETRY_DIR / "*.csv"))):
    d = read_csv(f)
    d["device"] = Path(f).stem.replace("Train_Test_IoT_", "")
    frames.append(d)
    print(f"  {Path(f).name:38s} shape={d.shape}")
phys = pd.concat(frames, ignore_index=True)
print("\nMerged physical dataset:", phys.shape)
print("Label counts:\n", phys["label"].value_counts().to_string())

# --------------------------------------------------------------------------------------
# 9. Physical layer: pre-processing and model
# --------------------------------------------------------------------------------------
section("STEP 9: Physical-layer model")
py = pd.to_numeric(phys["label"], errors="coerce").fillna(0).astype(int)
LEAKY_PHYS = ["label", "type", "ts", "date", "time"]
PX = to_numeric_frame(phys.drop(columns=[c for c in LEAKY_PHYS if c in phys.columns]))
print("Physical feature matrix:", PX.shape)

PXtr, PXte, pytr, pyte = train_test_split(PX, py, test_size=0.30, stratify=stratify_or_none(py),
                                          random_state=RANDOM_STATE)
pm = RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=RANDOM_STATE).fit(PXtr, pytr)
pp = pm.predict(PXte)
phys_res = scores(pyte, pp, pm.predict_proba(PXte)[:, 1])
print("PHYSICAL layer (Random Forest): " + "  ".join(f"{k}={v:.4f}" for k, v in phys_res.items()))

# --------------------------------------------------------------------------------------
# 10. Hybrid fused detector (feature-level fusion)
# --------------------------------------------------------------------------------------
section("STEP 10: Hybrid fused detector")
Xc = X.add_prefix("net_");  Xc["source"] = 0
Xp = PX.add_prefix("iot_"); Xp["source"] = 1
H = pd.concat([Xc, Xp], ignore_index=True).fillna(0)
hy = pd.concat([y, py], ignore_index=True)
print("Hybrid feature matrix:", H.shape)

HXtr, HXte, hytr, hyte = train_test_split(H, hy, test_size=0.30, stratify=stratify_or_none(hy),
                                          random_state=RANDOM_STATE)
hm = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE).fit(HXtr, hytr)
hp = hm.predict(HXte)
hyb_res = scores(hyte, hp, hm.predict_proba(HXte)[:, 1])
print("HYBRID fused detector (Random Forest): " +
      "  ".join(f"{k}={v:.4f}" for k, v in hyb_res.items()))

# --------------------------------------------------------------------------------------
# 11. Comparison
# --------------------------------------------------------------------------------------
section("STEP 11: Single-domain vs hybrid")
cyber_res = {k: results[best_name][k] for k in ["Accuracy", "Precision", "Recall", "F1", "AUC"]}
comp = pd.DataFrame({f"Cyber-only ({best_name})": cyber_res,
                     "Physical-only (RF)": phys_res,
                     "Hybrid fused (RF)": hyb_res})
print(comp.round(4).to_string())
comp.round(4).to_csv(RESULTS_DIR / "fusion_comparison.csv")

comp.loc[["Accuracy", "F1", "AUC"]].T.plot(kind="bar", figsize=(8, 4),
                                           color=["#2C6DB5", "#6FBF8E", "#E39B3C"])
plt.title("Detection Performance: Single-Domain vs Hybrid Fusion")
plt.ylabel("Score"); plt.ylim(0, 1.05); plt.xticks(rotation=0); plt.legend(loc="lower right")
save_plot("04_fusion_comparison.png")

# --------------------------------------------------------------------------------------
# 12. SHAP global explanation (optional package)
# --------------------------------------------------------------------------------------
section("STEP 12: SHAP global feature importance")
try:
    import shap
    samp = Xte.sample(min(SHAP_SAMPLES, len(Xte)), random_state=RANDOM_STATE)
    print(f"Computing SHAP values for {len(samp)} records (can take a few minutes) ...", flush=True)
    sv = shap.TreeExplainer(rf).shap_values(samp, check_additivity=False)
    # older SHAP: list [class0, class1]; newer SHAP: array (rows, features, classes)
    if isinstance(sv, list):
        sv_attack = sv[1]
    elif np.ndim(sv) == 3:
        sv_attack = sv[:, :, 1]
    else:
        sv_attack = sv
    shap.summary_plot(sv_attack, samp, plot_type="bar", show=False)
    plt.title("SHAP: mean |impact| on Attack prediction")
    save_plot("05_shap_importance.png")
    top = pd.Series(np.abs(sv_attack).mean(axis=0), index=samp.columns).sort_values(ascending=False)
    print("Top 10 features:\n", top.head(10).round(4).to_string())
except ImportError:
    print(f'SKIPPED: shap is not installed. Install with:  "{sys.executable}" -m pip install shap')

# --------------------------------------------------------------------------------------
# 13. LIME local explanation (optional package)
# --------------------------------------------------------------------------------------
section("STEP 13: LIME local explanation")
try:
    from lime.lime_tabular import LimeTabularExplainer
    feature_names = list(Xtr.columns)

    def predict_fn(arr):
        return rf.predict_proba(pd.DataFrame(arr, columns=feature_names))

    explainer = LimeTabularExplainer(Xtr.values, feature_names=feature_names,
                                     class_names=["Normal", "Attack"], mode="classification",
                                     random_state=RANDOM_STATE)
    attack_idx = np.where(yte.values == 1)[0]
    i = int(attack_idx[0]) if len(attack_idx) else 0
    print("Explaining test record", i, "| actual:", ["Normal", "Attack"][yte.iloc[i]],
          "| predicted:", ["Normal", "Attack"][rf.predict(Xte.iloc[[i]])[0]])
    exp = explainer.explain_instance(Xte.iloc[i].values, predict_fn, num_features=8)
    for rule, weight in exp.as_list():
        print(f"  {rule:40s} {'-> Attack' if weight > 0 else '-> Normal'} ({weight:+.4f})")
    exp.as_pyplot_figure()
    save_plot("06_lime_explanation.png")
except ImportError:
    print(f'SKIPPED: lime is not installed. Install with:  "{sys.executable}" -m pip install lime')

section("DONE")
print(f"All plots and result tables are in: {RESULTS_DIR}")
