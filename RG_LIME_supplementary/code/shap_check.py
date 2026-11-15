"""Agreement of LIME variants with TreeSHAP under two baselines:
global background (random training rows) vs same-crop background (training rows of the explained crop).
Reads ablation_instances.csv (written by ablation.py). Writes shap_check.json."""
import json, warnings
import numpy as np, pandas as pd, shap
from scipy.stats import spearmanr, wilcoxon
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBRegressor
warnings.filterwarnings("ignore")
SEED = 42
df = pd.read_csv("crop_yield.csv")
for c in ["Crop", "Season", "State"]:
    df[c] = df[c].astype(str).str.strip()
df = df[(df.Crop != "Coconut") & (df.Yield > 0)].copy()
df["log_yield"] = np.log1p(df.Yield); df["log_area"] = np.log1p(df.Area)
CAT = ["Crop", "Season", "State"]; F = CAT + ["Crop_Year", "log_area", "Annual_Rainfall"]
tr = df[df.Crop_Year <= 2015].reset_index(drop=True); te = df[df.Crop_Year > 2015].reset_index(drop=True)
enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(tr[CAT])
def X(d):
    x = d[F].copy(); x[CAT] = enc.transform(x[CAT]); return x.values.astype(float)
Xtr, Xte = X(tr), X(te)
model = XGBRegressor(n_estimators=800, learning_rate=0.05, max_depth=8, subsample=0.8, colsample_bytree=0.8,
                     random_state=SEED, n_jobs=-1).fit(Xtr, tr.log_yield.values)
NONCROP = [1, 2, 3, 4, 5]
res = pd.read_csv("ablation_instances.csv")
rng = np.random.RandomState(0)
bg_global = Xtr[rng.choice(len(Xtr), 200, replace=False)]
ex_global = shap.TreeExplainer(model, data=bg_global, feature_perturbation="interventional")
out_rows = []
for crop in res.crop.unique():
    code = float(list(enc.categories_[0]).index(crop))
    pool = Xtr[Xtr[:, 0] == code]
    bg_crop = pool[rng.choice(len(pool), min(200, len(pool)), replace=False)]
    ex_crop = shap.TreeExplainer(model, data=bg_crop, feature_perturbation="interventional")
    ids = res[(res.crop == crop) & (res.variant == "V4_rg_lime")].idx.values
    Sg, Sc = ex_global.shap_values(Xte[ids]), ex_crop.shap_values(Xte[ids])
    for n, i in enumerate(ids):
        for v in res.variant.unique():
            w = np.array(json.loads(res[(res.idx == i) & (res.variant == v) & (res.crop == crop)].w.iloc[0]))
            a = np.abs(w[NONCROP])
            rg_ = spearmanr(a, np.abs(Sg[n][NONCROP])).correlation
            rc_ = spearmanr(a, np.abs(Sc[n][NONCROP])).correlation
            out_rows.append(dict(crop=crop, idx=int(i), variant=v, rho_global_bg=rg_, rho_crop_bg=rc_))
o = pd.DataFrame(out_rows)
tab = o.groupby("variant")[["rho_global_bg", "rho_crop_bg"]].mean()
print(tab.round(3).to_string())
def paired(m, a="V4_rg_lime", b="V1_consensus"):
    x = o[o.variant == a].sort_values(["crop", "idx"])[m].values; y = o[o.variant == b].sort_values(["crop", "idx"])[m].values
    ok = ~(np.isnan(x) | np.isnan(y))
    return {"a": float(np.nanmean(x)), "b": float(np.nanmean(y)), "p": float(wilcoxon(x[ok], y[ok]).pvalue),
            "share_a_better": float(np.mean(x[ok] > y[ok]))}
R = {"table": tab.round(4).to_dict(orient="index"),
     "rg_vs_v1_crop_bg": paired("rho_crop_bg"), "rg_vs_v1_global_bg": paired("rho_global_bg")}
# gate validation against crop-background SHAP
acc = res[res.variant == "V4_rg_lime"][["crop", "idx", "accepted"]]
m = o[o.variant == "V4_rg_lime"].merge(acc, on=["crop", "idx"])
from scipy.stats import mannwhitneyu
R["gate_crop_bg"] = {"accepted": float(m[m.accepted].rho_crop_bg.mean()), "rejected": float(m[~m.accepted].rho_crop_bg.mean()),
                     "p": float(mannwhitneyu(m[m.accepted].rho_crop_bg.dropna(), m[~m.accepted].rho_crop_bg.dropna(), alternative="greater").pvalue)}
print(json.dumps(R, indent=1))
o.to_csv("shap_check_instances.csv", index=False)
json.dump(R, open("shap_check.json", "w"), indent=1)
