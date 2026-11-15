"""Bootstrap CIs, effect sizes and gate-component analysis from ablation_instances.csv (E4)."""
import json, numpy as np, pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu, rankdata
res = pd.read_csv("ablation_instances.csv")
B, rng = 10000, np.random.RandomState(0)
def get(v, m): return res[res.variant == v].sort_values(["crop", "idx"])[m].values
def rb_paired(d):
    d = d[d != 0]; r = rankdata(np.abs(d)); return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())
def boot_mean(d):
    bs = d[rng.randint(0, len(d), (B, len(d)))].mean(1); return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
out = {"paired_V4_vs_V1": {}, "gate": {}, "components": {}}
for m in ["fidelity", "stability", "gap_crop", "gap_global"]:
    d = get("V4_rg_lime", m) - get("V1_consensus", m)
    out["paired_V4_vs_V1"][m] = dict(mean_diff=float(d.mean()), ci=boot_mean(d), r_rb=rb_paired(d), p=float(wilcoxon(d).pvalue))
rg = res[res.variant == "V4_rg_lime"].reset_index(drop=True)
def gate_stats(mask, m):
    a, r = rg[m][mask].values, rg[m][~mask].values
    bs = [a[rng.randint(0, len(a), len(a))].mean() - r[rng.randint(0, len(r), len(r))].mean() for _ in range(B)]
    U = mannwhitneyu(a, r, alternative="greater")
    # random-filter baseline: same acceptance count drawn at random
    perm = np.array([rg[m].values[rng.permutation(len(rg))[:len(a)]].mean() for _ in range(B)])
    return dict(n_acc=int(len(a)), acc_rate=float(mask.mean()), acc=float(a.mean()), rej=float(r.mean()),
                diff=float(a.mean() - r.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                r_rb=float(2 * U.statistic / (len(a) * len(r)) - 1), p=float(U.pvalue),
                p_random_filter=float(np.mean(perm >= a.mean())))
masks = {"both": (rg.stability >= 0.8) & (rg.fidelity >= 0.25),
         "stability_only": rg.stability >= 0.8, "fidelity_only": rg.fidelity >= 0.25}
for k, msk in masks.items():
    out["components"][k] = {m: gate_stats(msk.values, m) for m in ["gap_crop", "gap_global"]}
# matched acceptance: single-criterion gates tuned to the same acceptance rate as the full gate
n = int(masks["both"].sum())
for k, col in [("stability_matched", "stability"), ("fidelity_matched", "fidelity")]:
    order = np.argsort(-(rg[col].values + 1e-9 * rg["fidelity"].values if col == "stability" else rg[col].values), kind="stable")
    msk = np.zeros(len(rg), bool); msk[order[:n]] = True
    out["components"][k] = {m: gate_stats(msk, m) for m in ["gap_crop", "gap_global"]}
print(json.dumps(out, indent=1)); json.dump(out, open("stats_ci.json", "w"), indent=1)
