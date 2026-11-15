"""Robustness experiments answering the main reviewer concerns for RG-LIME.
Same crops, calibration rows and test instances as ablation.py (identical random draws).

  python robustness.py samples   -> E1: standard LIME with 10x samples (30,000), the mechanism S-LIME uses
  python robustness.py rf        -> E2: full protocol on a Random Forest model (model-agnosticism)
  python robustness.py grid      -> E3: calibration grid extended to narrower kernel widths
Writes robust_<name>.csv and robust_<name>.json.
"""
import sys, json, warnings
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from rg_lime import CropConditionedLIME, deletion_faithfulness, topk_jaccard

warnings.filterwarnings("ignore")
EXP = sys.argv[1]
SEED, K, N_PER_CROP, N_CALIB, TAU_S, TAU_F = 42, 10, 30, 10, 0.8, 0.25
DEFAULT = (True, 0.75)

df = pd.read_csv("crop_yield.csv")
for c in ["Crop", "Season", "State"]:
    df[c] = df[c].astype(str).str.strip()
df = df[(df.Crop != "Coconut") & (df.Yield > 0)].copy()
df["log_yield"] = np.log1p(df.Yield); df["log_area"] = np.log1p(df.Area)
CAT = ["Crop", "Season", "State"]; NUM = ["Crop_Year", "log_area", "Annual_Rainfall"]
F = CAT + NUM; NAMES = ["Crop", "Season", "State", "Year", "Area", "Rainfall"]; CJ = 0
tr = df[df.Crop_Year <= 2015].reset_index(drop=True); te = df[df.Crop_Year > 2015].reset_index(drop=True)
enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(tr[CAT])
def X(d):
    x = d[F].copy(); x[CAT] = enc.transform(x[CAT]); return x.values.astype(float)
Xtr, Xte = X(tr), X(te)

if EXP == "rf":
    model = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=1).fit(Xtr, tr.log_yield.values)
else:
    model = XGBRegressor(n_estimators=800, learning_rate=0.05, max_depth=8, subsample=0.8, colsample_bytree=0.8,
                         random_state=SEED, n_jobs=1).fit(Xtr, tr.log_yield.values)
pred = model.predict
r2 = 1 - np.sum((pred(Xte) - te.log_yield.values) ** 2) / np.sum((te.log_yield.values - te.log_yield.mean()) ** 2)
print(EXP, "test R2", round(r2, 4), flush=True)

cat_idx = [0, 1, 2]; cat_names = {i: list(enc.categories_[i]) for i in cat_idx}
crop_code = {c: float(i) for i, c in enumerate(enc.categories_[0])}
cc = CropConditionedLIME(Xtr, Xtr[:, CJ], NAMES, cat_idx, cat_names, num_samples=3000)
if EXP == "grid":
    cc.GRID = [(d, w) for d in (True, False) for w in (0.05, 0.1, 0.15, 0.25, 0.5, 0.75)]
cc_big = CropConditionedLIME(Xtr, Xtr[:, CJ], NAMES, cat_idx, cat_names, num_samples=30000)

CROPS = ["Rice", "Wheat", "Maize", "Sugarcane", "Groundnut", "Potato", "Cotton(lint)", "Gram"]
rng = np.random.RandomState(SEED)
rows, cfgs = [], {}


def record(crop, i, x, variant, W, S, pool_crop):
    w = W.mean(0); J = topk_jaccard(W, exclude=(CJ,)); fid = float(np.mean(S))
    dtc, dbc = deletion_faithfulness(x, w, pred, pool_crop, k=2, exclude=(CJ,), rng=np.random.RandomState(int(i)))
    dtg, dbg = deletion_faithfulness(x, w, pred, Xtr, k=2, exclude=(CJ,), rng=np.random.RandomState(int(i)))
    rows.append(dict(crop=crop, idx=int(i), variant=variant, fidelity=fid, stability=J,
                     accepted=bool(J >= TAU_S and fid >= TAU_F), gap_crop=dtc - dbc, gap_global=dtg - dbg))


for crop in CROPS:
    code = crop_code[crop]
    cal = Xtr[(Xtr[:, CJ] == code) & (tr.Crop_Year.values == 2015)]
    cal = cal[rng.choice(len(cal), min(N_CALIB, len(cal)), replace=False)]
    ids = rng.choice(np.where(te.Crop.values == crop)[0], N_PER_CROP, replace=False)
    pool_crop = Xtr[Xtr[:, CJ] == code]
    if EXP in ("rf", "grid"):
        cfg, _ = cc.calibrate(code, cal, pred, conditioned=True, store=False); cfgs[crop] = list(cfg)
    for i in ids:
        x = Xte[i]
        if EXP == "samples":
            W, S = cc_big.explain_k(code, x, pred, K, conditioned=False, cfg=DEFAULT)
            record(crop, i, x, "LIME_30k", W, S, pool_crop)
        elif EXP == "rf":
            W, S = cc.explain_k(code, x, pred, K, conditioned=False, cfg=DEFAULT)
            record(crop, i, x, "LIME", W, S, pool_crop)
            W, S = cc.explain_k(code, x, pred, K, conditioned=True, cfg=cfg)
            record(crop, i, x, "RG_LIME", W, S, pool_crop)
        elif EXP == "grid":
            W, S = cc.explain_k(code, x, pred, K, conditioned=True, cfg=cfg)
            record(crop, i, x, "RG_LIME_ext", W, S, pool_crop)
    print(crop, "done", cfgs.get(crop, ""), flush=True)

res = pd.DataFrame(rows); res.to_csv("robust_%s.csv" % EXP, index=False)
out = {"test_r2": float(r2), "configs": cfgs, "summary": {}}
for v, g in res.groupby("variant"):
    out["summary"][v] = dict(n=len(g), fid_median=float(g.fidelity.median()), fid_mean=float(g.fidelity.mean()),
                             stab_mean=float(g.stability.mean()), acc=float(g.accepted.mean()),
                             gap_crop=float(g.gap_crop.mean()), gap_global=float(g.gap_global.mean()))
    a, r = g[g.accepted], g[~g.accepted]
    if len(a) > 2 and len(r) > 2:
        out["summary"][v].update(gap_crop_acc=float(a.gap_crop.mean()), gap_crop_rej=float(r.gap_crop.mean()),
                                 gap_global_acc=float(a.gap_global.mean()), gap_global_rej=float(r.gap_global.mean()),
                                 p_acc_rej_crop=float(mannwhitneyu(a.gap_crop, r.gap_crop, alternative="greater").pvalue),
                                 p_acc_rej_global=float(mannwhitneyu(a.gap_global, r.gap_global, alternative="greater").pvalue))
if EXP == "rf":
    a = res[res.variant == "RG_LIME"].sort_values(["crop", "idx"]); b = res[res.variant == "LIME"].sort_values(["crop", "idx"])
    out["tests"] = {m: float(wilcoxon(a[m].values, b[m].values).pvalue) for m in ["fidelity", "stability", "gap_crop", "gap_global"]}
print(json.dumps(out, indent=1))
json.dump(out, open("robust_%s.json" % EXP, "w"), indent=1)
