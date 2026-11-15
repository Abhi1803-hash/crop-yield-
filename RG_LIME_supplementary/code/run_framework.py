"""Runs the RG-LIME framework on the Indian crop yield data and compares it with standard LIME.
Needs crop_yield.csv and rg_lime.py in the same folder. Writes framework_results.json and figures/."""
import json, os, time, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBRegressor
from rg_lime import audit_features, CropConditionedLIME, gate, deletion_faithfulness

warnings.filterwarnings("ignore")
SEED, K, N_PER_CROP, N_CALIB = 42, 10, 30, 10
TAU_S, TAU_F = 0.8, 0.25
os.makedirs("figures", exist_ok=True)
R = {"K": K, "tau_s": TAU_S, "tau_f": TAU_F, "n_per_crop": N_PER_CROP}

# ---------------- data
df = pd.read_csv("crop_yield.csv")
for c in ["Crop", "Season", "State"]:
    df[c] = df[c].astype(str).str.strip()
df = df[(df.Crop != "Coconut") & (df.Yield > 0)].copy()

# ---------------- Stage 1: audit
aud = audit_features(df, "Yield", ["Production", "Annual_Rainfall", "Fertilizer", "Pesticide"],
                     ["Crop_Year", "State", "Crop", "Season"])
print(aud.to_string())
R["audit"] = aud.to_dict(orient="records")
flagged = sorted(set(aud.loc[aud.flagged, "column"]))
R["audit_flagged"] = flagged

df["log_yield"] = np.log1p(df.Yield); df["log_area"] = np.log1p(df.Area)
CAT = ["Crop", "Season", "State"]; NUM = ["Crop_Year", "log_area", "Annual_Rainfall"]
F = CAT + NUM; NAMES = ["Crop", "Season", "State", "Year", "Area", "Rainfall"]
CROP_J = 0

# ---------------- Stage 2: temporal split + model
tr = df[df.Crop_Year <= 2015].reset_index(drop=True)
te = df[df.Crop_Year > 2015].reset_index(drop=True)
enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(tr[CAT])
def X(d):
    x = d[F].copy(); x[CAT] = enc.transform(x[CAT]); return x.values.astype(float)
Xtr, Xte = X(tr), X(te)
model = XGBRegressor(n_estimators=800, learning_rate=0.05, max_depth=8, subsample=0.8, colsample_bytree=0.8,
                     random_state=SEED, n_jobs=-1).fit(Xtr, tr.log_yield.values)
pred = model.predict
cat_idx = [0, 1, 2]; cat_names = {i: list(enc.categories_[i]) for i in cat_idx}
crop_code = {c: float(i) for i, c in enumerate(enc.categories_[0])}

cc = CropConditionedLIME(Xtr, Xtr[:, CROP_J], NAMES, cat_idx, cat_names, num_samples=3000)
CROPS = ["Rice", "Wheat", "Maize", "Sugarcane", "Groundnut", "Potato", "Cotton(lint)", "Gram"]
rng = np.random.RandomState(SEED)
rows, calib = [], {}
t_std, t_rg = [], []
for crop in CROPS:
    code = crop_code[crop]
    # Stage 3 calibration on training-period rows (year 2015), never on test rows
    cal_rows = Xtr[(Xtr[:, CROP_J] == code) & (tr.Crop_Year.values == 2015)]
    cal_rows = cal_rows[rng.choice(len(cal_rows), min(N_CALIB, len(cal_rows)), replace=False)]
    cfg, cal_f = cc.calibrate(code, cal_rows, pred)
    calib[crop] = {"discretize": cfg[0], "kernel_width_factor": cfg[1], "calib_fidelity": cal_f}
    print(crop, "calibrated", cfg, round(cal_f, 3))
    pool = Xtr[Xtr[:, CROP_J] == code]
    ids = rng.choice(np.where(te.Crop.values == crop)[0], N_PER_CROP, replace=False)
    for i in ids:
        x = Xte[i]
        t0 = time.time()
        Ws, Ss = cc.explain_k(code, x, pred, K=K, conditioned=False, cfg=(True, 0.75))   # standard LIME
        t_std.append((time.time() - t0) / K); t0 = time.time()
        Wr, Sr = cc.explain_k(code, x, pred, K=K, conditioned=True)                      # RG-LIME
        t_rg.append((time.time() - t0) / K)
        for meth, W, S in [("standard", Ws, Ss), ("rg", Wr, Sr)]:
            g = gate(W, S, TAU_S, TAU_F, exclude=(CROP_J,))
            dt, db = deletion_faithfulness(x, g["weights"], pred, pool, k=2, exclude=(CROP_J,),
                                           rng=np.random.RandomState(int(i)))
            rows.append(dict(crop=crop, idx=int(i), method=meth, stability=g["stability"],
                             fidelity=g["fidelity"], accepted=g["accepted"], d_top=dt, d_bottom=db,
                             fid_all=S.tolist(), W=W.tolist(), w=g["weights"].tolist()))
    sub = pd.DataFrame([r for r in rows if r["crop"] == crop])
    print(sub.groupby("method")[["fidelity", "stability", "accepted", "d_top", "d_bottom"]].mean().round(3))

res = pd.DataFrame(rows)
R["calibration"] = calib
R["sec_per_explanation"] = {"standard": float(np.mean(t_std)), "rg": float(np.mean(t_rg))}

# ---------------- summaries
def summ(d):
    return {"fidelity_mean": float(d.fidelity.mean()), "fidelity_median": float(d.fidelity.median()),
            "stability_mean": float(d.stability.mean()), "accept_rate": float(d.accepted.mean()),
            "d_top": float(d.d_top.mean()), "d_bottom": float(d.d_bottom.mean()),
            "gap": float((d.d_top - d.d_bottom).mean()), "n": int(len(d))}
R["overall"] = {m: summ(res[res.method == m]) for m in ["standard", "rg"]}
R["per_crop"] = {c: {m: summ(res[(res.crop == c) & (res.method == m)]) for m in ["standard", "rg"]} for c in CROPS}
rg = res[res.method == "rg"]
R["rg_accepted_vs_rejected"] = {"accepted": summ(rg[rg.accepted]), "rejected": summ(rg[~rg.accepted])}

# paired test: deletion gap RG vs standard on the same instances
from scipy.stats import wilcoxon
a = res[res.method == "rg"].sort_values(["crop", "idx"]); b = res[res.method == "standard"].sort_values(["crop", "idx"])
ga, gb = (a.d_top - a.d_bottom).values, (b.d_top - b.d_bottom).values
st = wilcoxon(ga, gb)
R["wilcoxon_gap_rg_vs_std"] = {"stat": float(st.statistic), "p": float(st.pvalue),
                               "rg_better_share": float(np.mean(ga > gb))}
fa, fb = a.fidelity.values, b.fidelity.values
st2 = wilcoxon(fa, fb)
R["wilcoxon_fid_rg_vs_std"] = {"stat": float(st2.statistic), "p": float(st2.pvalue),
                               "rg_better_share": float(np.mean(fa > fb))}

# threshold sensitivity for RG-LIME
sens = []
for ts in [0.6, 0.7, 0.8, 0.9, 1.0]:
    for tf in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]:
        acc = (rg.stability >= ts) & (rg.fidelity >= tf)
        sens.append(dict(tau_s=ts, tau_f=tf, accept=float(acc.mean()),
                         gap_acc=float((rg.d_top - rg.d_bottom)[acc].mean()) if acc.any() else None,
                         gap_rej=float((rg.d_top - rg.d_bottom)[~acc].mean()) if (~acc).any() else None))
R["sensitivity"] = sens

# crop-wise drivers from accepted RG explanations (non-crop features), vs standard LIME
def shares(d):
    out = {}
    for c in CROPS:
        dd = d[d.crop == c]
        if len(dd) == 0:
            out[c] = None; continue
        M = np.abs(np.array(dd.w.tolist()))[:, 1:]
        s = M.mean(0); out[c] = dict(zip(NAMES[1:], (100 * s / s.sum()).round(1).tolist()))
    return out
R["shares_rg_accepted"] = shares(rg[rg.accepted])
R["shares_standard_all"] = shares(res[res.method == "standard"])
R["accepted_per_crop"] = {c: int(rg[(rg.crop == c)].accepted.sum()) for c in CROPS}
for k in ["overall", "rg_accepted_vs_rejected", "wilcoxon_gap_rg_vs_std", "wilcoxon_fid_rg_vs_std",
          "sec_per_explanation", "shares_rg_accepted", "accepted_per_crop"]:
    print(k, json.dumps(R[k], indent=1, default=str))

# ---------------- figures
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
lab = [c.replace("(lint)", "") for c in CROPS]
C_STD, C_RG = "#9AA5B1", "#2F6DB5"

# Fig A: fidelity and stability per crop, standard vs RG (median with IQR)
fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.7), sharey=True)
y = np.arange(len(CROPS))
for ax, metric, xl in [(axs[0], "fidelity", "Local fidelity ($R^2$)"), (axs[1], "stability", "Stability (Jaccard)")]:
    for m, col, off in [("standard", C_STD, 0.17), ("rg", C_RG, -0.17)]:
        med, lo, hi = [], [], []
        for c in CROPS:
            v = res[(res.crop == c) & (res.method == m)][metric]
            med.append(v.median()); lo.append(v.quantile(.25)); hi.append(v.quantile(.75))
        med, lo, hi = map(np.array, (med, lo, hi))
        ax.errorbar(med, y + off, xerr=[med - lo, hi - med], fmt="o", ms=3, color=col, lw=0.9,
                    capsize=0, label="Standard LIME" if m == "standard" else "RG-LIME")
    thr = TAU_F if metric == "fidelity" else TAU_S
    ax.axvline(thr, color="#B03A2E", ls="--", lw=0.7)
    ax.set_xlabel(xl); ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(-0.03, 1.03); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
axs[0].set_yticks(y); axs[0].set_yticklabels(lab); axs[0].invert_yaxis()
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=7, loc="upper center", ncol=2, bbox_to_anchor=(0.6, 1.0))
fig.subplots_adjust(left=0.24, right=0.97, bottom=0.17, top=0.9, wspace=0.12)
fig.savefig("figures/fig_fid_stab.pdf"); plt.close(fig)

# Fig B: deletion faithfulness
fig, ax = plt.subplots(figsize=(3.4, 2.1))
groups = [("Standard\nLIME", res[res.method == "standard"]), ("RG-LIME", rg),
          ("RG-LIME\naccepted", rg[rg.accepted]), ("RG-LIME\nrejected", rg[~rg.accepted])]
xx = np.arange(len(groups)); w = 0.36
ax.bar(xx - w / 2, [g.d_top.mean() for _, g in groups], w, color=C_RG, label="Top-2 features resampled")
ax.bar(xx + w / 2, [g.d_bottom.mean() for _, g in groups], w, color=C_STD, label="Bottom-2 features resampled")
ax.set_xticks(xx); ax.set_xticklabels([n for n, _ in groups]); ax.set_ylabel("Mean |$\\Delta$ prediction|")
ax.legend(frameon=False, fontsize=6.5, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
ax.set_ylim(0, 0.45); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("figures/fig_deletion.pdf"); plt.close(fig)

# Fig C: drivers heatmap (accepted RG explanations)
S = R["shares_rg_accepted"]; keep = [c for c in CROPS if S[c] is not None]
M = np.array([[S[c][f] for f in NAMES[1:]] for c in keep])
fig, ax = plt.subplots(figsize=(3.3, 2.4))
im = ax.imshow(M, cmap="Blues", aspect="auto", vmin=0)
ax.set_xticks(range(5)); ax.set_xticklabels(NAMES[1:], rotation=25, ha="right")
ax.set_yticks(range(len(keep))); ax.set_yticklabels([f"{c.replace('(lint)', '')} (n={R['accepted_per_crop'][c]})" for c in keep])
for a_ in range(M.shape[0]):
    for b_ in range(M.shape[1]):
        ax.text(b_, a_, f"{M[a_, b_]:.0f}", ha="center", va="center", fontsize=6.5,
                color="white" if M[a_, b_] > M.max() * 0.6 else "black")
fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Share of |weight| (%)")
fig.tight_layout(); fig.savefig("figures/fig_drivers_rg.pdf"); plt.close(fig)

# Fig D: threshold sensitivity
fig, ax = plt.subplots(figsize=(3.4, 1.9))
sd = pd.DataFrame(sens)
for ts, col in zip([0.6, 0.8, 1.0], ["#8FB3DE", "#2F6DB5", "#16365F"]):
    s = sd[sd.tau_s == ts]; ax.plot(s.tau_f, 100 * s.accept, "-o", ms=2.5, color=col, label=f"$\\tau_s$ = {ts}")
ax.axvline(TAU_F, color="#B03A2E", ls="--", lw=0.7)
ax.set_xlabel("Fidelity threshold $\\tau_f$"); ax.set_ylabel("Accepted (%)")
ax.legend(frameon=False, fontsize=6.5); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("figures/fig_sensitivity.pdf"); plt.close(fig)

res.drop(columns=["W"]).to_csv("framework_explanations.csv", index=False)
json.dump(R, open("framework_results.json", "w"), indent=1, default=str)
print("done")
