"""Ablation study, TreeSHAP comparison and global-pool deletion test for RG-LIME.
Uses the same model, crops and test instances as run_framework.py (same random draws).
Writes ablation_results.json, ablation_instances.csv and figures/fig_deletion2.pdf."""
import json, warnings, itertools
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from scipy.stats import spearmanr, wilcoxon
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBRegressor
from rg_lime import CropConditionedLIME, gate, deletion_faithfulness, topk_jaccard

warnings.filterwarnings("ignore")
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
model = XGBRegressor(n_estimators=800, learning_rate=0.05, max_depth=8, subsample=0.8, colsample_bytree=0.8,
                     random_state=SEED, n_jobs=-1).fit(Xtr, tr.log_yield.values)
pred = model.predict
cat_idx = [0, 1, 2]; cat_names = {i: list(enc.categories_[i]) for i in cat_idx}
crop_code = {c: float(i) for i, c in enumerate(enc.categories_[0])}
cc = CropConditionedLIME(Xtr, Xtr[:, CJ], NAMES, cat_idx, cat_names, num_samples=3000)
tshap = shap.TreeExplainer(model)
NONCROP = [1, 2, 3, 4, 5]

CROPS = ["Rice", "Wheat", "Maize", "Sugarcane", "Groundnut", "Potato", "Cotton(lint)", "Gram"]
rng = np.random.RandomState(SEED)
VARIANTS = ["V0_single", "V1_consensus", "V2_cons_calib", "V3_cons_cond", "V4_rg_lime"]
rows, cfgs = [], {}


def reproducibility(W, n_splits=10):
    """Expected top-3 Jaccard between two independent consensus explanations (5 seeds each)."""
    r = np.random.RandomState(0); out = []
    for _ in range(n_splits):
        p = r.permutation(len(W)); a, b = W[p[:5]].mean(0), W[p[5:]].mean(0)
        out.append(topk_jaccard(np.vstack([a, b]), exclude=(CJ,)))
    return float(np.mean(out))


def shap_agree(w, s):
    a, b = np.abs(w[NONCROP]), np.abs(s[NONCROP])
    rho = spearmanr(a, b).correlation
    top_w, top_s = set(np.argsort(-a)[:2]), set(np.argsort(-b)[:2])
    return float(rho), len(top_w & top_s) / 2.0


for crop in CROPS:
    code = crop_code[crop]
    cal = Xtr[(Xtr[:, CJ] == code) & (tr.Crop_Year.values == 2015)]
    cal = cal[rng.choice(len(cal), min(N_CALIB, len(cal)), replace=False)]
    ids = rng.choice(np.where(te.Crop.values == crop)[0], N_PER_CROP, replace=False)
    cfg_cond, _ = cc.calibrate(code, cal, pred, conditioned=True, store=False)
    cfg_unc, _ = cc.calibrate(code, cal, pred, conditioned=False, store=False)
    cfgs[crop] = {"conditioned": cfg_cond, "unconditioned": cfg_unc}
    pool_crop = Xtr[Xtr[:, CJ] == code]
    S_shap = tshap.shap_values(Xte[ids])
    for n, i in enumerate(ids):
        x = Xte[i]
        runs = {
            "V1_consensus": cc.explain_k(code, x, pred, K, conditioned=False, cfg=DEFAULT),
            "V2_cons_calib": cc.explain_k(code, x, pred, K, conditioned=False, cfg=cfg_unc),
            "V3_cons_cond": cc.explain_k(code, x, pred, K, conditioned=True, cfg=DEFAULT),
            "V4_rg_lime": cc.explain_k(code, x, pred, K, conditioned=True, cfg=cfg_cond),
        }
        W1, S1 = runs["V1_consensus"]
        runs = {"V0_single": (W1[:1], S1[:1]), **runs}
        for v, (W, S) in runs.items():
            w = W.mean(0)
            J = topk_jaccard(W, exclude=(CJ,)) if len(W) > 1 else topk_jaccard(W1, exclude=(CJ,))
            rep = reproducibility(W) if len(W) > 1 else J
            fid = float(np.mean(S))
            acc = bool(J >= TAU_S and fid >= TAU_F)
            dtc, dbc = deletion_faithfulness(x, w, pred, pool_crop, k=2, exclude=(CJ,), rng=np.random.RandomState(int(i)))
            dtg, dbg = deletion_faithfulness(x, w, pred, Xtr, k=2, exclude=(CJ,), rng=np.random.RandomState(int(i)))
            rho, top2 = shap_agree(w, S_shap[n])
            rows.append(dict(crop=crop, idx=int(i), variant=v, fidelity=fid, stability=J, reproducibility=rep,
                             accepted=acc, gap_crop=dtc - dbc, gap_global=dtg - dbg, d_top_global=dtg,
                             d_bottom_global=dbg, shap_rho=rho, shap_top2=top2,
                             w=json.dumps(w.round(6).tolist()), shap=json.dumps(S_shap[n].round(6).tolist())))
    print(crop, "done", cfgs[crop], flush=True)

res = pd.DataFrame(rows); res.to_csv("ablation_instances.csv", index=False)
A = {"configs": {c: {k: list(v) for k, v in d.items()} for c, d in cfgs.items()}}
cols = ["fidelity", "stability", "reproducibility", "accepted", "gap_crop", "gap_global", "shap_rho", "shap_top2"]
tab = res.groupby("variant")[cols].mean().reindex(VARIANTS)
tab["fidelity_median"] = res.groupby("variant").fidelity.median().reindex(VARIANTS)
A["ablation"] = tab.round(4).to_dict(orient="index")
print(tab.round(3).to_string())

# paired tests full RG-LIME vs consensus LIME (V1) and vs single-seed (V0)
def paired(metric, a="V4_rg_lime", b="V1_consensus"):
    x = res[res.variant == a].sort_values(["crop", "idx"])[metric].values
    y = res[res.variant == b].sort_values(["crop", "idx"])[metric].values
    return {"mean_a": float(x.mean()), "mean_b": float(y.mean()), "p": float(wilcoxon(x, y).pvalue),
            "share_a_better": float(np.mean(x > y))}
A["tests_vs_V1"] = {m: paired(m) for m in ["gap_global", "gap_crop", "shap_rho", "fidelity"]}
A["tests_vs_V0"] = {m: paired(m, b="V0_single") for m in ["gap_global", "shap_rho"]}

# gate validation with independent criteria (global pool and SHAP)
rg = res[res.variant == "V4_rg_lime"]
A["gate_validation"] = {k: {m: float(g[m].mean()) for m in ["gap_global", "gap_crop", "shap_rho", "shap_top2"]} | {"n": int(len(g))}
                        for k, g in [("accepted", rg[rg.accepted]), ("rejected", rg[~rg.accepted])]}
from scipy.stats import mannwhitneyu
A["gate_validation"]["mwu_p_gap_global"] = float(mannwhitneyu(rg[rg.accepted].gap_global, rg[~rg.accepted].gap_global, alternative="greater").pvalue)
A["gate_validation"]["mwu_p_shap_rho"] = float(mannwhitneyu(rg[rg.accepted].shap_rho, rg[~rg.accepted].shap_rho, alternative="greater").pvalue)

# sensitivity of gate validation (global pool) across thresholds
sens = []
for ts, tf in itertools.product([0.6, 0.7, 0.8, 0.9, 1.0], [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]):
    a = (rg.stability >= ts) & (rg.fidelity >= tf)
    if a.any() and (~a).any():
        sens.append(dict(tau_s=ts, tau_f=tf, gap_global_acc=float(rg.gap_global[a].mean()),
                         gap_global_rej=float(rg.gap_global[~a].mean()),
                         shap_acc=float(rg.shap_rho[a].mean()), shap_rej=float(rg.shap_rho[~a].mean())))
sd = pd.DataFrame(sens)
A["sens_global_all_better"] = bool((sd.gap_global_acc > sd.gap_global_rej).all())
A["sens_shap_all_better"] = bool((sd.shap_acc > sd.shap_rej).all())
A["sens_n"] = len(sd)

# SHAP-based driver shares for comparison with RG-LIME accepted shares
A["shap_shares"] = {}
for crop in CROPS:
    s = np.abs(np.array([json.loads(v) for v in rg[rg.crop == crop].shap]))[:, NONCROP].mean(0)
    A["shap_shares"][crop] = dict(zip(NAMES[1:], (100 * s / s.sum()).round(1).tolist()))
for k in ["tests_vs_V1", "tests_vs_V0", "gate_validation", "sens_global_all_better", "sens_shap_all_better", "sens_n"]:
    print(k, json.dumps(A[k], indent=1))
json.dump(A, open("ablation_results.json", "w"), indent=1)

# Figure: deletion gap under both pools + SHAP agreement for the ablation variants
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
lab = ["LIME\n(1 seed)", "+Cons.", "+Cons.\n+Calib.", "+Cons.\n+Cond.", "RG-LIME\n(full)"]
fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.0))
x = np.arange(len(VARIANTS)); w = 0.38
axs[0].bar(x - w / 2, tab.gap_crop, w, color="#2F6DB5", label="Same-crop pool")
axs[0].bar(x + w / 2, tab.gap_global, w, color="#9AA5B1", label="Global pool")
axs[0].axhline(0, color="k", lw=0.5); axs[0].set_ylabel("Deletion gap")
axs[0].legend(frameon=False, fontsize=5.8, loc="upper left")
axs[1].bar(x, tab.shap_rho, 0.6, color="#2F6DB5"); axs[1].set_ylabel("Spearman $\\rho$ with TreeSHAP")
for ax in axs:
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=5.6); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(w_pad=0.6); fig.savefig("figures/fig_ablation.pdf"); plt.close(fig)
print("done")
