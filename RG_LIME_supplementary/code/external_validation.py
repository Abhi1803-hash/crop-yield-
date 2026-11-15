"""External validation of RG-LIME on official DES/UPAg state-wise estimates (2021-22 to 2024-25).
Inputs: ext_train.csv (harmonised 1997-2019) and ext_test.csv (2021-22..2025-26), built by harmonise.py.
Rainfall is not available for the new years, so all models here use crop, season, state, year and log(area).
Writes external_results.json."""
import json, time, warnings
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from rg_lime import CropConditionedLIME, gate, deletion_faithfulness

warnings.filterwarnings("ignore")
SEED, K, N_PER, N_CAL, TAU_S, TAU_F = 42, 10, 20, 10, 0.8, 0.25
tr = pd.read_csv("ext_train.csv"); te_all = pd.read_csv("ext_test.csv")
for d in (tr, te_all):
    d["y"] = np.log1p(d.Yield); d["log_area"] = np.log1p(d.Area)
te = te_all[te_all.Crop_Year <= 2024].reset_index(drop=True)
te25 = te_all[te_all.Crop_Year == 2025].reset_index(drop=True)
CAT = ["Crop", "Season", "State"]; NUM = ["Crop_Year", "log_area"]; F = CAT + NUM
NAMES = ["Crop", "Season", "State", "Year", "Area"]; CJ = 0
R = {"n_train": len(tr), "n_test": len(te), "n_test_2025": len(te25), "test_years": "2021-22 to 2024-25",
     "n_states_test": int(te.State.nunique()), "n_crops_test": int(te.Crop.nunique())}

enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(tr[CAT])
def X(d):
    x = d[F].copy(); x[CAT] = enc.transform(x[CAT]); return x.values.astype(float)
Xtr, Xte, X25 = X(tr), X(te), X(te25)

def metrics(y, p):
    return {"R2": float(r2_score(y, p)), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": float(mean_absolute_error(y, p)), "MAE_orig": float(mean_absolute_error(np.expm1(y), np.expm1(p)))}

models = {
    "Linear Regression": Pipeline([("pre", ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CAT),
                                                              ("n", StandardScaler(), NUM)])), ("m", LinearRegression())]),
    "Decision Tree": DecisionTreeRegressor(min_samples_leaf=2, random_state=SEED),
    "Random Forest": RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=SEED),
    "XGBoost": XGBRegressor(n_estimators=800, learning_rate=0.05, max_depth=8, subsample=0.8, colsample_bytree=0.8,
                            n_jobs=-1, random_state=SEED)}
R["accuracy"], R["accuracy_2025"] = {}, {}
for name, m in models.items():
    if name == "Linear Regression":
        m.fit(tr[F], tr.y); p, p25 = m.predict(te[F]), m.predict(te25[F])
    else:
        m.fit(Xtr, tr.y); p, p25 = m.predict(Xte), m.predict(X25)
    R["accuracy"][name] = metrics(te.y, p); R["accuracy_2025"][name] = metrics(te25.y, p25)
    print(name, {k: round(v, 3) for k, v in R["accuracy"][name].items()}, "2025:", round(R["accuracy_2025"][name]["R2"], 3))
xgb = models["XGBoost"]; pred = xgb.predict
R["xgb_r2_by_year"] = {int(y): float(r2_score(te.y[te.Crop_Year == y], xgb.predict(Xte[te.Crop_Year.values == y])))
                       for y in sorted(te.Crop_Year.unique())}

# ---------------- LIME: standard vs RG-LIME on the external years
cat_idx = [0, 1, 2]; cat_names = {i: list(enc.categories_[i]) for i in cat_idx}
code = {c: float(i) for i, c in enumerate(enc.categories_[0])}
cc = CropConditionedLIME(Xtr, Xtr[:, CJ], NAMES, cat_idx, cat_names, num_samples=3000)
CROPS = ["Rice", "Wheat", "Maize", "Sugarcane", "Groundnut", "Cotton(lint)", "Gram"]
rng = np.random.RandomState(SEED); rows = []
t0 = time.time()
for crop in CROPS:
    c = code[crop]
    cal = Xtr[(Xtr[:, CJ] == c) & (tr.Crop_Year.values == 2019)]
    cal = cal[rng.choice(len(cal), min(N_CAL, len(cal)), replace=False)]
    cfg, _ = cc.calibrate(c, cal, pred)
    pool_crop = Xtr[Xtr[:, CJ] == c]
    ids = rng.choice(np.where(te.Crop.values == crop)[0], N_PER, replace=False)
    for i in ids:
        x = Xte[i]
        for meth, (W, S) in [("standard", cc.explain_k(c, x, pred, K, conditioned=False, cfg=(True, 0.75))),
                             ("rg", cc.explain_k(c, x, pred, K, conditioned=True))]:
            g = gate(W, S, TAU_S, TAU_F, exclude=(CJ,))
            tc, bc = deletion_faithfulness(x, g["weights"], pred, pool_crop, k=2, exclude=(CJ,), rng=np.random.RandomState(int(i)))
            tg, bg = deletion_faithfulness(x, g["weights"], pred, Xtr, k=2, exclude=(CJ,), rng=np.random.RandomState(int(i)))
            rows.append(dict(crop=crop, idx=int(i), method=meth, fidelity=g["fidelity"], stability=g["stability"],
                             accepted=g["accepted"], gap_crop=tc - bc, gap_global=tg - bg))
    print(crop, cfg, flush=True)
res = pd.DataFrame(rows); res.to_csv("external_lime_instances.csv", index=False)
R["lime_seconds"] = round(time.time() - t0, 1)

def summ(d):
    return {"n": int(len(d)), "fidelity_mean": float(d.fidelity.mean()), "fidelity_median": float(d.fidelity.median()),
            "stability_mean": float(d.stability.mean()), "accept_rate": float(d.accepted.mean()),
            "gap_crop": float(d.gap_crop.mean()), "gap_global": float(d.gap_global.mean())}
R["lime"] = {m: summ(res[res.method == m]) for m in ["standard", "rg"]}
a = res[res.method == "rg"].sort_values(["crop", "idx"]); b = res[res.method == "standard"].sort_values(["crop", "idx"])
R["lime_tests"] = {m: {"p": float(wilcoxon(a[m].values, b[m].values).pvalue), "rg_better_share": float(np.mean(a[m].values > b[m].values))}
                   for m in ["fidelity", "stability", "gap_crop", "gap_global"]}
rg = res[res.method == "rg"]
R["gate"] = {"accepted": summ(rg[rg.accepted]), "rejected": summ(rg[~rg.accepted])}
print(json.dumps({k: R[k] for k in ["lime", "lime_tests", "gate", "xgb_r2_by_year"]}, indent=1))
json.dump(R, open("external_results.json", "w"), indent=1)
print("done")
