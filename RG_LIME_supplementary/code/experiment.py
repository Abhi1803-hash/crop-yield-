"""
Explainable Multi-Crop Yield Prediction in India Using XGBoost and LIME
Full experiment pipeline (runs on Google Colab or any Python 3.9+ machine).

Colab setup (first cell):
    !pip install xgboost lime scikit-learn pandas matplotlib
    # upload crop_yield.csv (Kaggle / Mendeley "Crop Yield in Indian States", 19,689 rows)

Outputs: results.json, figures/*.pdf, tables printed to console.
"""
import json, os, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from lime.lime_tabular import LimeTabularExplainer

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
os.makedirs("figures", exist_ok=True)
R = {}  # all results

# ---------------------------------------------------------------- 1. Data
df = pd.read_csv("crop_yield.csv")
for c in ["Crop", "Season", "State"]:
    df[c] = df[c].astype(str).str.strip()
R["raw_rows"] = len(df)

# Data audit: fertilizer & pesticide per hectare are one national value per year
df["fert_per_ha"] = df.Fertilizer / df.Area
df["pest_per_ha"] = df.Pesticide / df.Area
aud = df.groupby("Crop_Year")[["fert_per_ha", "pest_per_ha"]].agg(lambda s: s.max() - s.min())
R["audit_max_within_year_range_fert"] = float(aud.fert_per_ha.max())
R["audit_max_within_year_range_pest"] = float(aud.pest_per_ha.max())
R["audit_corr_logarea_logfert"] = float(np.corrcoef(np.log1p(df.Area), np.log1p(df.Fertilizer))[0, 1])
R["audit_corr_logarea_logpest"] = float(np.corrcoef(np.log1p(df.Area), np.log1p(df.Pesticide))[0, 1])

# Coconut yield is recorded in nuts/ha (other crops in t/ha) -> excluded for unit consistency
R["coconut_rows_removed"] = int((df.Crop == "Coconut").sum())
df = df[df.Crop != "Coconut"].copy()
R["zero_yield_rows_removed"] = int((df.Yield <= 0).sum())
df = df[df.Yield > 0].copy()
df["log_yield"] = np.log1p(df.Yield)
df["log_area"] = np.log1p(df.Area)
R["clean_rows"] = len(df)
R["n_crops"] = int(df.Crop.nunique()); R["n_states"] = int(df.State.nunique())
R["n_seasons"] = int(df.Season.nunique())
R["years"] = [int(df.Crop_Year.min()), int(df.Crop_Year.max())]
R["yield_stats"] = {k: float(v) for k, v in df.Yield.describe().items()}

CAT = ["Crop", "Season", "State"]
NUM = ["Crop_Year", "log_area", "Annual_Rainfall"]
FEATS = CAT + NUM
TARGET = "log_yield"

# ---------------------------------------------------------------- 2. Splits
idx_tr_r, idx_te_r = train_test_split(df.index, test_size=0.2, random_state=SEED)
TEMP_CUT = 2015
idx_tr_t = df.index[df.Crop_Year <= TEMP_CUT]
idx_te_t = df.index[df.Crop_Year > TEMP_CUT]
R["split_sizes"] = {"random_train": len(idx_tr_r), "random_test": len(idx_te_r),
                    "temporal_train": len(idx_tr_t), "temporal_test": len(idx_te_t)}

ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)


def tree_X(fit_idx, idx, cols=FEATS, cats=CAT):
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    enc.fit(df.loc[fit_idx, cats])
    X = df.loc[idx, cols].copy()
    X[cats] = enc.transform(X[cats])
    return X.values.astype(float), enc


def models():
    lr = Pipeline([("pre", ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ("num", StandardScaler(), NUM)])), ("m", LinearRegression())])
    return {
        "Linear Regression": ("lr", lr),
        "Decision Tree": ("tree", DecisionTreeRegressor(min_samples_leaf=2, random_state=SEED)),
        "Random Forest": ("tree", RandomForestRegressor(n_estimators=300, min_samples_leaf=1,
                                                         n_jobs=-1, random_state=SEED)),
        "XGBoost": ("tree", XGBRegressor(n_estimators=800, learning_rate=0.05, max_depth=8,
                                         subsample=0.8, colsample_bytree=0.8, min_child_weight=1,
                                         n_jobs=-1, random_state=SEED)),
    }


def metrics(y, p):
    out = {"R2": r2_score(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
           "MAE": mean_absolute_error(y, p)}
    # back-transformed MAE in original yield units (t/ha)
    out["MAE_tha"] = mean_absolute_error(np.expm1(y), np.expm1(p))
    return {k: float(v) for k, v in out.items()}


def run_scheme(tr, te, name):
    res, fitted = {}, {}
    ytr, yte = df.loc[tr, TARGET].values, df.loc[te, TARGET].values
    Xtr_t, enc = tree_X(tr, tr); Xte_t, _ = tree_X(tr, te)
    for mname, (kind, m) in models().items():
        t0 = time.time()
        if kind == "lr":
            m.fit(df.loc[tr, FEATS], ytr); p = m.predict(df.loc[te, FEATS])
        else:
            m.fit(Xtr_t, ytr); p = m.predict(Xte_t)
        res[mname] = metrics(yte, p); res[mname]["fit_s"] = round(time.time() - t0, 2)
        fitted[mname] = m
        print(f"[{name}] {mname:18s} R2={res[mname]['R2']:.4f} RMSE={res[mname]['RMSE']:.4f} "
              f"MAE={res[mname]['MAE']:.4f}")
    return res, fitted, (Xtr_t, Xte_t, enc, ytr, yte)


R["random"], fit_r, data_r = run_scheme(idx_tr_r, idx_te_r, "random")
R["temporal"], fit_t, data_t = run_scheme(idx_tr_t, idx_te_t, "temporal")

# 5-fold CV on the random-split training set (mean +- std R2)
R["cv5"] = {}
kf = KFold(5, shuffle=True, random_state=SEED)
Xtr_t, _, _, ytr, _ = data_r
for mname, (kind, m) in models().items():
    if kind == "lr":
        s = cross_val_score(m, df.loc[idx_tr_r, FEATS], ytr, cv=kf, scoring="r2")
    else:
        s = cross_val_score(m, Xtr_t, ytr, cv=kf, scoring="r2")
    R["cv5"][mname] = {"mean": float(s.mean()), "std": float(s.std())}
    print(f"[cv5] {mname:18s} {s.mean():.4f} +- {s.std():.4f}")

# Leakage check: adding Production (Yield = Production / Area) to XGBoost
Xl_tr, _ = tree_X(idx_tr_r, idx_tr_r, FEATS + ["Production"]);
Xl_te, _ = tree_X(idx_tr_r, idx_te_r, FEATS + ["Production"])
xl = models()["XGBoost"][1].fit(Xl_tr, df.loc[idx_tr_r, TARGET].values)
R["leak_with_production_random"] = metrics(df.loc[idx_te_r, TARGET].values, xl.predict(Xl_te))
print("[leak] with Production:", R["leak_with_production_random"])

# ---------------------------------------------------------------- 3. LIME on XGBoost (temporal split)
xgb = fit_t["XGBoost"]
Xtr, Xte, enc, ytr, yte = data_t
cat_idx = [FEATS.index(c) for c in CAT]
cat_names = {i: list(enc.categories_[k]) for k, i in enumerate(cat_idx)}
pretty = {"Crop": "Crop", "Season": "Season", "State": "State", "Crop_Year": "Year",
          "log_area": "Area", "Annual_Rainfall": "Rainfall"}
explainer = LimeTabularExplainer(Xtr, mode="regression", feature_names=[pretty[f] for f in FEATS],
                                 categorical_features=cat_idx, categorical_names=cat_names,
                                 discretize_continuous=True, random_state=SEED)
test_df = df.loc[idx_te_t].reset_index(drop=True)
CROPS = ["Rice", "Wheat", "Maize", "Sugarcane", "Groundnut", "Potato", "Cotton(lint)", "Gram"]
CROPS = [c for c in CROPS if (test_df.Crop == c).sum() >= 15]
N_PER_CROP, NS = 30, 5000
rng = np.random.RandomState(SEED)
crop_abs, crop_sign, fidelity = {}, {}, []
for crop in CROPS:
    ids = test_df.index[test_df.Crop == crop].values
    ids = rng.choice(ids, size=min(N_PER_CROP, len(ids)), replace=False)
    W = np.zeros((len(ids), len(FEATS)))
    for j, i in enumerate(ids):
        e = explainer.explain_instance(Xte[i], xgb.predict, num_features=len(FEATS), num_samples=NS)
        for f, w in e.as_map()[0] if 0 in e.as_map() else list(e.as_map().values())[0]:
            W[j, f] = w
        fidelity.append(e.score)
    crop_abs[crop] = np.abs(W).mean(0).tolist(); crop_sign[crop] = W.mean(0).tolist()
    print(f"[lime] {crop}: n={len(ids)}", dict(zip(FEATS, np.round(np.abs(W).mean(0), 3))))
R["lime_crops"] = CROPS
R["lime_features"] = [pretty[f] for f in FEATS]
R["lime_abs"] = crop_abs; R["lime_sign"] = crop_sign
R["lime_fidelity_mean"] = float(np.mean(fidelity)); R["lime_fidelity_std"] = float(np.std(fidelity))
R["lime_n_explanations"] = len(fidelity)

# Global agreement: mean |LIME| over all explained instances vs XGBoost gain importance
lime_global = np.mean(np.array(list(crop_abs.values())), axis=0)
gain = xgb.get_booster().get_score(importance_type="gain")
gain_vec = np.array([gain.get(f"f{i}", 0.0) for i in range(len(FEATS))])
from scipy.stats import spearmanr
rho, pval = spearmanr(lime_global, gain_vec)
R["global_lime"] = dict(zip(R["lime_features"], lime_global.tolist()))
R["global_gain"] = dict(zip(R["lime_features"], (gain_vec / gain_vec.sum()).tolist()))
R["spearman_lime_vs_gain"] = {"rho": float(rho), "p": float(pval)}
print("[agree] spearman", rho, pval)

# Stability check: 10 LIME runs (different seeds) on 20 random test instances
stab_ids = rng.choice(len(Xte), 20, replace=False)
top1_agree, jacc3 = [], []
for i in stab_ids:
    tops = []
    for s in range(10):
        ex = LimeTabularExplainer(Xtr, mode="regression", feature_names=R["lime_features"],
                                  categorical_features=cat_idx, categorical_names=cat_names,
                                  discretize_continuous=True, random_state=s)
        e = ex.explain_instance(Xte[i], xgb.predict, num_features=len(FEATS), num_samples=NS)
        m = sorted(list(e.as_map().values())[0], key=lambda t: -abs(t[1]))
        tops.append([f for f, _ in m[:3]])
    t1 = [t[0] for t in tops]
    top1_agree.append(max(t1.count(v) for v in set(t1)) / len(t1))
    pairs = [(a, b) for a in range(10) for b in range(a + 1, 10)]
    jacc3.append(np.mean([len(set(tops[a]) & set(tops[b])) / len(set(tops[a]) | set(tops[b])) for a, b in pairs]))
R["stability_top1_agreement"] = float(np.mean(top1_agree))
R["stability_top3_jaccard"] = float(np.mean(jacc3))
print("[stab] top1", R["stability_top1_agreement"], "jacc3", R["stability_top3_jaccard"])

# Spurious-explanation demo: XGBoost with raw Fertilizer & Pesticide (no Production)
F2 = FEATS + ["Fertilizer", "Pesticide"]
X2tr, enc2 = tree_X(idx_tr_t, idx_tr_t, F2); X2te, _ = tree_X(idx_tr_t, idx_te_t, F2)
x2 = models()["XGBoost"][1].fit(X2tr, ytr)
R["raw_inputs_temporal"] = metrics(yte, x2.predict(X2te))
names2 = [pretty.get(f, f) for f in F2]
ex2 = LimeTabularExplainer(X2tr, mode="regression", feature_names=names2,
                           categorical_features=cat_idx, categorical_names=cat_names,
                           discretize_continuous=True, random_state=SEED)
W2 = []
for i in rng.choice(len(X2te), 100, replace=False):
    e = ex2.explain_instance(X2te[i], x2.predict, num_features=len(F2), num_samples=NS)
    w = np.zeros(len(F2))
    for f, v in list(e.as_map().values())[0]:
        w[f] = v
    W2.append(np.abs(w))
R["raw_inputs_lime_abs"] = dict(zip(names2, np.mean(W2, 0).tolist()))
print("[raw] metrics", R["raw_inputs_temporal"], "lime", R["raw_inputs_lime_abs"])

# ---------------------------------------------------------------- 4. Figures
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
# Fig 1: model comparison, random vs temporal R2
ms = list(R["random"].keys())
fig, ax = plt.subplots(figsize=(3.4, 2.2))
x = np.arange(len(ms)); w = 0.38
ax.bar(x - w / 2, [R["random"][m]["R2"] for m in ms], w, label="Random split", color="#4C72B0")
ax.bar(x + w / 2, [R["temporal"][m]["R2"] for m in ms], w, label="Temporal split", color="#DD8452")
ax.set_xticks(x); ax.set_xticklabels(["LR", "DT", "RF", "XGB"]); ax.set_ylabel("Test $R^2$ (log yield)")
ax.set_ylim(0, 1.12); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("figures/fig_models.pdf"); plt.close(fig)

# Fig 2: crop x feature LIME heatmap, row-normalised (% share of total |weight| per crop)
M = np.array([crop_abs[c] for c in CROPS]); M = 100 * M / M.sum(1, keepdims=True)
R["lime_share_pct"] = {c: dict(zip(R["lime_features"], M[k].round(1).tolist())) for k, c in enumerate(CROPS)}
fig, ax = plt.subplots(figsize=(3.4, 2.6))
im = ax.imshow(M, cmap="Blues", aspect="auto", vmin=0)
ax.set_xticks(range(len(FEATS))); ax.set_xticklabels(R["lime_features"], rotation=30, ha="right")
ax.set_yticks(range(len(CROPS))); ax.set_yticklabels([c.replace("(lint)", "") for c in CROPS])
for a in range(M.shape[0]):
    for b in range(M.shape[1]):
        ax.text(b, a, f"{M[a, b]:.0f}", ha="center", va="center", fontsize=6,
                color="white" if M[a, b] > M.max() * 0.6 else "black")
fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Share of |LIME weight| (%)")
fig.tight_layout(); fig.savefig("figures/fig_lime_heatmap.pdf"); plt.close(fig)

# Fig 3: one local LIME explanation (first Rice instance)
i0 = test_df.index[test_df.Crop == "Rice"].values[0]
e = explainer.explain_instance(Xte[i0], xgb.predict, num_features=6, num_samples=NS)
import re
def readable(lbl):  # convert log(1+area) thresholds back to hectares
    if "Area" not in lbl:
        return lbl
    return re.sub(r"(\d+\.\d+)", lambda m: f"{np.expm1(float(m.group(1))):,.0f} ha", lbl)
lst = [(readable(l), v) for l, v in e.as_list()][::-1]
fig, ax = plt.subplots(figsize=(3.4, 2.0))
ax.barh([l for l, _ in lst], [v for _, v in lst], color=["#55A868" if v > 0 else "#C44E52" for _, v in lst])
ax.axvline(0, color="k", lw=0.6); ax.set_xlabel("LIME weight (effect on log yield)")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("figures/fig_lime_local.pdf"); plt.close(fig)
r0 = test_df.loc[i0]
R["local_example"] = {"crop": r0.Crop, "state": r0.State, "season": r0.Season, "year": int(r0.Crop_Year),
                      "actual_tha": float(r0.Yield), "pred_tha": float(np.expm1(xgb.predict(Xte[i0:i0 + 1])[0])),
                      "weights": lst[::-1], "score": float(e.score)}

# Fig 4: predicted vs actual (temporal, XGBoost)
p = xgb.predict(Xte)
fig, ax = plt.subplots(figsize=(3.4, 2.4))
ax.scatter(yte, p, s=3, alpha=0.35, color="#4C72B0")
lim = [0, max(yte.max(), p.max())]; ax.plot(lim, lim, "k--", lw=0.7)
ax.set_xlabel("Actual log(1+yield)"); ax.set_ylabel("Predicted log(1+yield)")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("figures/fig_pred_actual.pdf"); plt.close(fig)

json.dump(R, open("results.json", "w"), indent=2, default=str)
print("done")
