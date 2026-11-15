"""External validation v2 (pre-specified extension of external_validation.py).
Changes: explain EVERY 2021-22..2024-25 record of the seven study crops (no sampling), and report per-crop
accuracy for all crops with >= 40 external records. Everything else is identical.
Writes external_v2_results.json and external_v2_instances.csv."""
import json, time, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon, mannwhitneyu
from sklearn.metrics import r2_score
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBRegressor
from rg_lime import CropConditionedLIME, gate, deletion_faithfulness

warnings.filterwarnings("ignore")
SEED, K, N_CAL, TAU_S, TAU_F = 42, 10, 10, 0.8, 0.25
tr = pd.read_csv("ext_train.csv"); te = pd.read_csv("ext_test.csv")
for d in (tr, te):
    d["y"] = np.log1p(d.Yield); d["log_area"] = np.log1p(d.Area)
te = te[te.Crop_Year <= 2024].reset_index(drop=True)
CAT = ["Crop", "Season", "State"]; NUM = ["Crop_Year", "log_area"]; F = CAT + NUM
NAMES = ["Crop", "Season", "State", "Year", "Area"]; CJ = 0
enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(tr[CAT])
def X(d):
    x = d[F].copy(); x[CAT] = enc.transform(x[CAT]); return x.values.astype(float)
Xtr, Xte = X(tr), X(te)
xgb = XGBRegressor(n_estimators=800, learning_rate=0.05, max_depth=8, subsample=0.8, colsample_bytree=0.8,
                   n_jobs=1, random_state=SEED).fit(Xtr, tr.y)
R = {}
cnt = te.Crop.value_counts(); big = cnt[cnt >= 40].index.tolist()
p_all = xgb.predict(Xte)
R["per_crop_r2"] = {c: {"n": int(cnt[c]), "r2": float(r2_score(te.y[te.Crop == c], p_all[te.Crop.values == c]))} for c in big}
R["per_crop_r2_summary"] = {"n_crops": len(big), "median": float(np.median([v["r2"] for v in R["per_crop_r2"].values()])),
                            "n_above_0.5": int(sum(v["r2"] > 0.5 for v in R["per_crop_r2"].values()))}

cat_idx = [0, 1, 2]; cat_names = {i: list(enc.categories_[i]) for i in cat_idx}
code = {c: float(i) for i, c in enumerate(enc.categories_[0])}
CROPS = ["Rice", "Wheat", "Maize", "Sugarcane", "Groundnut", "Cotton(lint)", "Gram"]

def run_crop(crop):
    rng = np.random.RandomState(SEED + CROPS.index(crop))
    cc = CropConditionedLIME(Xtr, Xtr[:, CJ], NAMES, cat_idx, cat_names, num_samples=3000)
    c = code[crop]; pred = xgb.predict
    cal = Xtr[(Xtr[:, CJ] == c) & (tr.Crop_Year.values == 2019)]
    cal = cal[rng.choice(len(cal), min(N_CAL, len(cal)), replace=False)]
    cfg, _ = cc.calibrate(c, cal, pred)
    pool_crop = Xtr[Xtr[:, CJ] == c]; out = []
    for i in np.where(te.Crop.values == crop)[0]:
        x = Xte[i]
        for meth, (W, S) in [("standard", cc.explain_k(c, x, pred, K, conditioned=False, cfg=(True, 0.75))),
                             ("rg", cc.explain_k(c, x, pred, K, conditioned=True))]:
            g = gate(W, S, TAU_S, TAU_F, exclude=(CJ,))
            tc, bc = deletion_faithfulness(x, g["weights"], pred, pool_crop, k=2, exclude=(CJ,), rng=np.random.RandomState(int(i)))
            tg, bg = deletion_faithfulness(x, g["weights"], pred, Xtr, k=2, exclude=(CJ,), rng=np.random.RandomState(int(i)))
            out.append(dict(crop=crop, idx=int(i), year=int(te.Crop_Year[i]), method=meth, fidelity=g["fidelity"],
                            stability=g["stability"], accepted=g["accepted"], gap_crop=tc - bc, gap_global=tg - bg))
    return out, crop, cfg

t0 = time.time()
parts = Parallel(n_jobs=2, verbose=0)(delayed(run_crop)(c) for c in CROPS)
res = pd.DataFrame([r for p, _, _ in parts for r in p]); res.to_csv("external_v2_instances.csv", index=False)
R["calibration"] = {c: list(cfg) for _, c, cfg in parts}; R["seconds"] = round(time.time() - t0, 1)

def summ(d):
    return {"n": int(len(d)), "fidelity_mean": float(d.fidelity.mean()), "fidelity_median": float(d.fidelity.median()),
            "stability_mean": float(d.stability.mean()), "accept_rate": float(d.accepted.mean()),
            "gap_crop": float(d.gap_crop.mean()), "gap_global": float(d.gap_global.mean())}
R["lime"] = {m: summ(res[res.method == m]) for m in ["standard", "rg"]}
a = res[res.method == "rg"].sort_values(["crop", "idx"]); b = res[res.method == "standard"].sort_values(["crop", "idx"])
R["lime_tests"] = {m: {"p": float(wilcoxon(a[m].values, b[m].values).pvalue), "rg_better_share": float(np.mean(a[m].values > b[m].values)),
                       "mean_diff": float((a[m].values - b[m].values).mean())} for m in ["fidelity", "stability", "gap_crop", "gap_global"]}
R["per_crop"] = {c: {m: summ(res[(res.crop == c) & (res.method == m)]) for m in ["standard", "rg"]} for c in CROPS}
rg = res[res.method == "rg"]
R["gate"] = {"accepted": summ(rg[rg.accepted]), "rejected": summ(rg[~rg.accepted]),
             "mwu_p_gap_crop": float(mannwhitneyu(rg[rg.accepted].gap_crop, rg[~rg.accepted].gap_crop, alternative="greater").pvalue),
             "mwu_p_gap_global": float(mannwhitneyu(rg[rg.accepted].gap_global, rg[~rg.accepted].gap_global, alternative="greater").pvalue)}
print(json.dumps({k: R[k] for k in ["per_crop_r2_summary", "lime", "lime_tests", "gate", "seconds"]}, indent=1))
json.dump(R, open("external_v2_results.json", "w"), indent=1)
print("done")
