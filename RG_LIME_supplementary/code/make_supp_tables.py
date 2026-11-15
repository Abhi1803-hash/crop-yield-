"""Generate every number-bearing table of the RG-LIME supplementary material directly from the
experiment outputs, so that no value is typed by hand. Run from the paper folder:
    python supp/make_supp_tables.py   ->  supp/tables.tex, supp/fig_ext_fid_stab.pdf"""
import json, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
from harmonise import CROP_MAP, UNIT_DIV

R0 = json.load(open("results.json")); FR = json.load(open("framework_results.json"))
AB = json.load(open("ablation_results.json")); SC = json.load(open("shap_check.json"))
E1 = json.load(open("external_results.json")); E2 = json.load(open("external_v2_results.json"))
abl = pd.read_csv("ablation_instances.csv"); ext = pd.read_csv("external_v2_instances.csv")
CROPS = ["Rice", "Wheat", "Maize", "Sugarcane", "Groundnut", "Potato", "Cotton(lint)", "Gram"]
lab = lambda c: c.replace("(lint)", "").replace("&Mustard", "\\& Mustard").replace("(Green Gram)", "")
f3 = lambda v: f"{v:.3f}"
out = []

def table(label, caption, colspec, header, rows, note=None, size="\\small"):
    t = [f"\\begin{{table}}[H]\\centering{size}", f"\\caption{{{caption}}}\\label{{{label}}}",
         f"\\begin{{tabular}}{{{colspec}}}\\toprule", header + " \\\\ \\midrule"]
    t += [" & ".join(map(str, r)) + " \\\\" for r in rows]
    t.append("\\bottomrule\\end{tabular}")
    if note:
        t.append(f"\\par\\smallskip\\parbox{{0.92\\linewidth}}{{\\footnotesize {note}}}")
    t.append("\\end{table}\n")
    out.append("\n".join(t))

# S1 data summary
ys = R0["yield_stats"]
table("tab:s_data", "Data set after cleaning (main analysis).", "@{}ll@{}", "Item & Value",
      [["Raw records", f"{R0['raw_rows']:,}"], ["Coconut records removed (yield in nuts/ha)", R0["coconut_rows_removed"]],
       ["Zero-yield records removed", R0["zero_yield_rows_removed"]], ["Records used", f"{R0['clean_rows']:,}"],
       ["Crops / states and UTs / seasons", f"{R0['n_crops']} / {R0['n_states']} / {R0['n_seasons']}"],
       ["Years", f"{R0['years'][0]}--{R0['years'][1]}"],
       ["Yield median (IQR)", f"{ys['50%']:.2f} ({ys['25%']:.2f}--{ys['75%']:.2f})"],
       ["Yield maximum", f"{ys['max']:.2f}"],
       ["Temporal split: train 1997--2015 / test 2016--2020", f"{R0['split_sizes']['temporal_train']:,} / {R0['split_sizes']['temporal_test']:,}"],
       ["Random split: train / test (80/20)", f"{R0['split_sizes']['random_train']:,} / {R0['split_sizes']['random_test']:,}"]],
      note="Yield is in the units of the source data (t/ha for most crops; bales/ha for cotton, jute and mesta).")

# S2 full audit table
au = pd.DataFrame(FR["audit"])
def fmt_stat(v):
    return f"{v:.3f}" if abs(v) >= 1e-3 and abs(v) < 1e3 else f"{v:.1e}"
table("tab:s_audit", "Complete output of the feature audit (Stage 1). Flagged rows are in bold.", "@{}lllc@{}",
      "Column & Test & Statistic & Flagged",
      [[(f"\\textbf{{{r.column}}}" if r.flagged else r.column).replace("_", "\\_"),
        r.test.replace("_", "\\_").replace("~", "$\\sim$").replace("Crop\\_Year", "year").replace("x f(", "$\\times f$("),
        fmt_stat(r.statistic), "yes" if r.flagged else "no"] for r in au.itertuples()],
      note="Leakage statistic: $R^2_{\\text{leak}}$ (flag if $\\ge 0.95$). Derivation statistic: largest within-group "
           "coefficient of variation of column/area (flag if $< 10^{-3}$).")

# S3 per-hectare check and leakage / raw-input experiments
ri = R0["raw_inputs_temporal"]; rl = R0["raw_inputs_lime_abs"]; lk = R0["leak_with_production_random"]
table("tab:s_leak", "Effect of the audited columns on accuracy and explanations.", "@{}lc@{}", "Quantity & Value",
      [["Max.\\ within-year range of fertilizer per ha (kg/ha)", f"{R0['audit_max_within_year_range_fert']:.1e}"],
       ["Max.\\ within-year range of pesticide per ha (kg/ha)", f"{R0['audit_max_within_year_range_pest']:.1e}"],
       ["Corr.\\ $\\log(1{+}\\text{area})$ vs.\\ $\\log(1{+}\\text{fertilizer})$", f3(R0["audit_corr_logarea_logfert"])],
       ["Corr.\\ $\\log(1{+}\\text{area})$ vs.\\ $\\log(1{+}\\text{pesticide})$", f3(R0["audit_corr_logarea_logpest"])],
       ["XGBoost random-split $R^2$ with production added", f3(lk["R2"])],
       ["XGBoost temporal $R^2$ with fertilizer and pesticide added", f3(ri["R2"])],
       ["Standard LIME mean $|w|$: fertilizer / pesticide / rainfall", f"{rl['Fertilizer']:.3f} / {rl['Pesticide']:.3f} / {rl['Rainfall']:.3f}"]],
      note="The last row uses 100 random temporal-test records explained with standard LIME.")

# S4 models: hyperparameters + CV
cv = R0["cv5"]
table("tab:s_models", "Model settings and 5-fold cross-validation on the random-split training set.", "@{}llc@{}",
      "Model & Settings & CV $R^2$ (mean $\\pm$ sd)",
      [["LR", "one-hot categories, standardized numeric inputs", f"{cv['Linear Regression']['mean']:.3f} $\\pm$ {cv['Linear Regression']['std']:.3f}"],
       ["DT", "min.\\ 2 samples per leaf", f"{cv['Decision Tree']['mean']:.3f} $\\pm$ {cv['Decision Tree']['std']:.3f}"],
       ["RF", "300 trees", f"{cv['Random Forest']['mean']:.3f} $\\pm$ {cv['Random Forest']['std']:.3f}"],
       ["XGBoost", "800 trees, lr 0.05, depth 8, row/col.\\ subsample 0.8", f"{cv['XGBoost']['mean']:.3f} $\\pm$ {cv['XGBoost']['std']:.3f}"]],
      note="Tree models use ordinal-encoded categories; random seed 42 throughout.")

# S5 calibration
cal = FR["calibration"]; calx = E2["calibration"]
rows = []
for c in CROPS:
    m = cal[c]; x = calx.get(c)
    rows.append([lab(c), "on" if m["discretize"] else "off", f"{m['kernel_width_factor']:.2f}", f3(m["calib_fidelity"]),
                 ("on" if x[0] else "off") if x else "--", f"{x[1]:.2f}" if x else "--"])
table("tab:s_calib", "Per-crop LIME settings chosen by calibration (Stage 3).", "@{}lccccc@{}",
      "Crop & \\multicolumn{3}{c}{Main study (calib.\\ year 2015)} & \\multicolumn{2}{c}{External (calib.\\ year 2019)} \\\\ "
      "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6} & Discretize & Width$/\\sqrt{d}$ & Calib.\\ fidelity & Discretize & Width$/\\sqrt{d}$",
      rows, note="Grid: discretization on/off $\\times$ kernel width $\\{0.25, 0.5, 0.75\\}\\sqrt{d}$; ten calibration rows per crop from the last training year. Potato is not covered by the external release.")

# S6 per-crop main results
rows = []
for c in CROPS:
    s, g = FR["per_crop"][c]["standard"], FR["per_crop"][c]["rg"]
    rows.append([lab(c), f3(s["fidelity_mean"]), f3(g["fidelity_mean"]), f"{s['stability_mean']:.2f}", f"{g['stability_mean']:.2f}",
                 f"{100*s['accept_rate']:.0f}", f"{100*g['accept_rate']:.0f}", f3(s["gap"]), f3(g["gap"])])
o = FR["overall"]
rows.append(["\\textbf{All}", f3(o["standard"]["fidelity_mean"]), f3(o["rg"]["fidelity_mean"]), f"{o['standard']['stability_mean']:.2f}",
             f"{o['rg']['stability_mean']:.2f}", f"{100*o['standard']['accept_rate']:.1f}", f"{100*o['rg']['accept_rate']:.1f}",
             f3(o["standard"]["gap"]), f3(o["rg"]["gap"])])
table("tab:s_percrop", "Per-crop results on the main test (30 records per crop; S = standard LIME, RG = RG-LIME).", "@{}lcccccccc@{}",
      "Crop & \\multicolumn{2}{c}{Fidelity (mean)} & \\multicolumn{2}{c}{Stability} & \\multicolumn{2}{c}{Accepted (\\%)} & \\multicolumn{2}{c}{Gap, same-crop} \\\\ "
      "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9} & S & RG & S & RG & S & RG & S & RG", rows)

# S7 full sensitivity grid (same-crop gap from framework; global gap recomputed from ablation instances)
v4 = abl[abl.variant == "V4_rg_lime"]
sens = pd.DataFrame(FR["sensitivity"]); rows = []
for r in sens.itertuples():
    acc = (v4.stability >= r.tau_s) & (v4.fidelity >= r.tau_f)
    gg_a = v4.gap_global[acc].mean() if acc.any() else np.nan; gg_r = v4.gap_global[~acc].mean() if (~acc).any() else np.nan
    rows.append([f"{r.tau_s:.1f}", f"{r.tau_f:.2f}", f"{100*r.accept:.1f}", f3(r.gap_acc), f3(r.gap_rej), f3(gg_a), f3(gg_r)])
out.append("\\begingroup\\small\\setlength{\\LTcapwidth}{\\linewidth}\n\\begin{longtable}{@{}ccccccc@{}}\n"
           "\\caption{Full threshold sensitivity of the gate on the main test (240 RG-LIME explanations).}\\label{tab:s_sens}\\\\\n\\toprule\n"
           "$\\tau_s$ & $\\tau_f$ & Accepted (\\%) & \\multicolumn{2}{c}{Gap, same-crop (acc./rej.)} & \\multicolumn{2}{c}{Gap, global (acc./rej.)} \\\\ \\midrule\\endfirsthead\n"
           "\\toprule $\\tau_s$ & $\\tau_f$ & Accepted (\\%) & \\multicolumn{2}{c}{Same-crop} & \\multicolumn{2}{c}{Global} \\\\ \\midrule\\endhead\n"
           + "\n".join(" & ".join(r) + " \\\\" for r in rows) + "\n\\bottomrule\n\\end{longtable}\\endgroup\n")
all_better = all(float(r[3]) > float(r[4]) and float(r[5]) > float(r[6]) for r in rows)

# S8 ablation statistics
t1, t0 = AB["tests_vs_V1"], AB["tests_vs_V0"]
fmtp = lambda p: f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"
table("tab:s_abltests", "Paired Wilcoxon tests for the ablation (240 instances).", "@{}lcccc@{}",
      "Comparison & Metric & Mean (V4) & Mean (other) & $p$",
      [["V4 vs.\\ V1", "Fidelity", f3(t1["fidelity"]["mean_a"]), f3(t1["fidelity"]["mean_b"]), fmtp(t1["fidelity"]["p"])],
       ["V4 vs.\\ V1", "Gap, same-crop", f3(t1["gap_crop"]["mean_a"]), f3(t1["gap_crop"]["mean_b"]), fmtp(t1["gap_crop"]["p"])],
       ["V4 vs.\\ V1", "Gap, global", f3(t1["gap_global"]["mean_a"]), f3(t1["gap_global"]["mean_b"]), fmtp(t1["gap_global"]["p"])],
       ["V4 vs.\\ V0", "Gap, global", f3(t0["gap_global"]["mean_a"]), f3(t0["gap_global"]["mean_b"]), fmtp(t0["gap_global"]["p"])],
       ["V4 vs.\\ V1", "$\\rho$ with same-crop TreeSHAP", f3(SC["rg_vs_v1_crop_bg"]["a"]), f3(SC["rg_vs_v1_crop_bg"]["b"]), fmtp(SC["rg_vs_v1_crop_bg"]["p"])],
       ["V4 vs.\\ V1", "$\\rho$ with global TreeSHAP", f3(SC["rg_vs_v1_global_bg"]["a"]), f3(SC["rg_vs_v1_global_bg"]["b"]), fmtp(SC["rg_vs_v1_global_bg"]["p"])]],
      note="V0: standard LIME, one seed; V1: standard LIME, 10-seed consensus; V4: full RG-LIME.")

table("tab:s_shap", "Spearman agreement with interventional TreeSHAP for every ablation variant.", "@{}lcc@{}",
      "Variant & Global background & Same-crop background",
      [[k.replace("_", " ").replace("V0 single", "V0 LIME, 1 seed").replace("V1 consensus", "V1 + consensus")
         .replace("V2 cons calib", "V2 + calibration").replace("V3 cons cond", "V3 + conditioning").replace("V4 rg lime", "V4 RG-LIME"),
        f3(v["rho_global_bg"]), f3(v["rho_crop_bg"])] for k, v in SC["table"].items()],
      note=f"Gate check (same-crop background): accepted {SC['gate_crop_bg']['accepted']:.3f} vs.\\ rejected {SC['gate_crop_bg']['rejected']:.3f}, one-sided Mann--Whitney $p = {SC['gate_crop_bg']['p']:.2f}$.")

# S9 driver shares: RG accepted vs standard
rows = []
F5 = ["Season", "State", "Year", "Area", "Rainfall"]
for c in CROPS:
    for name, src in [("RG-LIME (acc.)", FR["shares_rg_accepted"]), ("Standard LIME", FR["shares_standard_all"])]:
        sh = src[c]
        rows.append([lab(c) if name.startswith("RG") else "", name] + [f"{sh[f]:.1f}" for f in F5])
table("tab:s_drivers", "Share of mean absolute attribution (\\%) per driver: accepted RG-LIME explanations versus all standard LIME explanations.",
      "@{}llccccc@{}", "Crop & Method & Season & State & Year & Area & Rainfall", rows, size="\\footnotesize")

# S10 external harmonisation
inv = sorted(CROP_MAP.items(), key=lambda kv: kv[0])
half = (len(inv) + 1) // 2
rows = []
for i in range(half):
    a = inv[i]; b = inv[i + half] if i + half < len(inv) else ("", "")
    rows.append([a[0].replace("&", "\\&"), a[1].replace("&", "\\&"), b[0].replace("&", "\\&"), b[1].replace("&", "\\&")])
table("tab:s_cropmap", "Crop names in the DES 2021--22 to 2025--26 release and in the training data.", "@{}llll@{}",
      "DES name & Training name & DES name & Training name", rows, size="\\footnotesize",
      note="Units: DES yields (kg/ha) are divided by 1000 for all crops except cotton (divided by 170, bales of 170 kg) and jute and mesta (divided by 180, bales of 180 kg), matching the training data. "
           "Seasons: autumn and whole year $\\rightarrow$ kharif; winter $\\rightarrow$ kharif for rice and rabi otherwise; rabi and summer unchanged. "
           "Only states present in the training data are kept.")

# S11 external accuracy
acc, acc25 = E1["accuracy"], E1["accuracy_2025"]
table("tab:s_extacc", f"External accuracy (training 1997--2019, {E1['n_train']:,} records; no rainfall).", "@{}lcccccc@{}",
      "Model & \\multicolumn{3}{c}{2021--22 to 2024--25 ($n=" + f"{E1['n_test']:,}" + "$)} & \\multicolumn{3}{c}{2025--26 ($n=" + f"{E1['n_test_2025']}" + "$)} \\\\ "
      + "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7} & $R^2$ & RMSE & MAE & $R^2$ & RMSE & MAE",
      [[m.replace("Linear Regression", "LR").replace("Decision Tree", "DT").replace("Random Forest", "RF"),
        f3(acc[m]["R2"]), f3(acc[m]["RMSE"]), f"{acc[m]['MAE_orig']:.2f}", f3(acc25[m]["R2"]), f3(acc25[m]["RMSE"]), f"{acc25[m]['MAE_orig']:.2f}"] for m in acc],
      note="RMSE on log yield; MAE in the original units. XGBoost $R^2$ by year: " +
           ", ".join(f"{int(k)}--{str(int(k)+1)[-2:]}: {v:.3f}" for k, v in E1["xgb_r2_by_year"].items()) + ".")

pc = sorted(E2["per_crop_r2"].items(), key=lambda kv: -kv[1]["n"])
half = (len(pc) + 1) // 2; rows = []
for i in range(half):
    a = pc[i]; b = pc[i + half] if i + half < len(pc) else None
    rows.append([lab(a[0]), a[1]["n"], f3(a[1]["r2"])] + ([lab(b[0]), b[1]["n"], f3(b[1]["r2"])] if b else ["", "", ""]))
table("tab:s_extcrop", "External within-crop $R^2$ of XGBoost for the 22 crops with at least 40 records (2021--22 to 2024--25).",
      "@{}lcc@{\\hspace{1.5em}}lcc@{}", "Crop & $n$ & $R^2$ & Crop & $n$ & $R^2$", rows, size="\\footnotesize",
      note=f"Within-crop $R^2$ removes between-crop variance and is therefore lower than the pooled value (median {E2['per_crop_r2_summary']['median']:.2f}; "
           f"{E2['per_crop_r2_summary']['n_above_0.5']} of {E2['per_crop_r2_summary']['n_crops']} crops above 0.5).")

# S12 external per-crop LIME
EC = ["Rice", "Wheat", "Maize", "Sugarcane", "Groundnut", "Cotton(lint)", "Gram"]
rows = []
for c in EC:
    s, g = E2["per_crop"][c]["standard"], E2["per_crop"][c]["rg"]
    rows.append([lab(c), s["n"], f3(s["fidelity_median"]), f3(g["fidelity_median"]), f"{s['stability_mean']:.2f}", f"{g['stability_mean']:.2f}",
                 f"{100*g['accept_rate']:.0f}", f3(s["gap_crop"]), f3(g["gap_crop"]), f3(s["gap_global"]), f3(g["gap_global"])])
L = E2["lime"]
rows.append(["\\textbf{All}", L["rg"]["n"], f3(L["standard"]["fidelity_median"]), f3(L["rg"]["fidelity_median"]), f"{L['standard']['stability_mean']:.2f}",
             f"{L['rg']['stability_mean']:.2f}", f"{100*L['rg']['accept_rate']:.1f}", f3(L["standard"]["gap_crop"]), f3(L["rg"]["gap_crop"]),
             f3(L["standard"]["gap_global"]), f3(L["rg"]["gap_global"])])
T = E2["lime_tests"]; G = E2["gate"]
table("tab:s_extlime", "External explanation results per crop (all 847 records; S = standard LIME, RG = RG-LIME).", "@{}lcccccccccc@{}",
      "Crop & $n$ & \\multicolumn{2}{c}{Fid.\\ (median)} & \\multicolumn{2}{c}{Stability} & Acc.\\ (\\%) & \\multicolumn{2}{c}{Gap, same-crop} & \\multicolumn{2}{c}{Gap, global} \\\\ "
      "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11} & & S & RG & S & RG & RG & S & RG & S & RG", rows, size="\\footnotesize",
      note=f"Paired Wilcoxon $p$ (RG vs.\\ S): fidelity {fmtp(T['fidelity']['p'])}, stability {fmtp(T['stability']['p'])}, same-crop gap {fmtp(T['gap_crop']['p'])}, global gap {fmtp(T['gap_global']['p'])}. "
           f"Gate: accepted vs.\\ rejected same-crop gap {G['accepted']['gap_crop']:.3f} vs.\\ {G['rejected']['gap_crop']:.3f} (one-sided Mann--Whitney $p$ = {fmtp(G['mwu_p_gap_crop'])}); "
           f"global gap {G['accepted']['gap_global']:.3f} vs.\\ {G['rejected']['gap_global']:.3f} ($p$ = {fmtp(G['mwu_p_gap_global'])}). "
           f"Share of records where RG-LIME's gap exceeds standard LIME's: {100*T['gap_crop']['rg_better_share']:.0f}\\%.")

L1, T1 = E1["lime"], E1["lime_tests"]
table("tab:s_firstrun", "First external run on 20 random records per crop (140 explanations), reported for transparency.", "@{}lccc@{}",
      "Metric & Standard LIME & RG-LIME & Wilcoxon $p$",
      [["Fidelity (median)", f3(L1["standard"]["fidelity_median"]), f3(L1["rg"]["fidelity_median"]), fmtp(T1["fidelity"]["p"])],
       ["Stability (mean)", f"{L1['standard']['stability_mean']:.2f}", f"{L1['rg']['stability_mean']:.2f}", fmtp(T1["stability"]["p"])],
       ["Gap, same-crop", f3(L1["standard"]["gap_crop"]), f3(L1["rg"]["gap_crop"]), fmtp(T1["gap_crop"]["p"])],
       ["Gap, global", f3(L1["standard"]["gap_global"]), f3(L1["rg"]["gap_global"]), fmtp(T1["gap_global"]["p"])],
       ["Gap acc./rej., same-crop", "--", f"{E1['gate']['accepted']['gap_crop']:.3f} / {E1['gate']['rejected']['gap_crop']:.3f}", "--"],
       ["Gap acc./rej., global", "--", f"{E1['gate']['accepted']['gap_global']:.3f} / {E1['gate']['rejected']['gap_global']:.3f}", "--"]],
      note="This run was too small to resolve the faithfulness comparisons, so the complete set of 847 records was explained (Table~\\ref{tab:s_extlime}).")

open("supp/tables.tex", "w").write("\n".join(out))

# Figure: external fidelity and stability per crop
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.6), sharey=True)
y = np.arange(len(EC))
for ax, met, xl in [(axs[0], "fidelity", "Local fidelity ($R^2$)"), (axs[1], "stability", "Stability (Jaccard)")]:
    for m, col, off, nm in [("standard", "#9AA5B1", 0.17, "Standard LIME"), ("rg", "#2F6DB5", -0.17, "RG-LIME")]:
        d = [ext[(ext.crop == c) & (ext.method == m)][met] for c in EC]
        med = np.array([v.median() for v in d]); lo = np.array([v.quantile(.25) for v in d]); hi = np.array([v.quantile(.75) for v in d])
        ax.errorbar(med, y + off, xerr=[med - lo, hi - med], fmt="o", ms=3, color=col, lw=0.9, label=nm)
    ax.axvline(0.25 if met == "fidelity" else 0.8, color="#B03A2E", ls="--", lw=0.7)
    ax.set_xlabel(xl); ax.set_xlim(-0.03, 1.03); ax.spines[["top", "right"]].set_visible(False)
axs[0].set_yticks(y); axs[0].set_yticklabels([lab(c) for c in EC]); axs[0].invert_yaxis()
axs[0].legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig("supp/fig_ext_fid_stab.pdf"); plt.close(fig)
print("tables written; all 35 settings accepted>rejected on both gaps:", all_better)
