"""
RG-LIME: A Reliability-Gated LIME Framework for Crop Yield Prediction
=====================================================================
Five stages, each usable on its own:
  1. audit_features()        - flags target leakage and deterministic (formula-derived) columns
  2. temporal split          - done by the caller (train on past years, test on future years)
  3. CropConditionedLIME     - LIME whose perturbation neighbourhood is drawn from the same crop,
                               with kernel width / discretisation chosen per crop by fidelity
  4. consensus + gate        - K seeds per instance; consensus weights; accept only if
                               stability >= tau_s and fidelity >= tau_f
  5. deletion_faithfulness() - checks that accepted explanations point at features that really
                               move the model's prediction
"""
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer


# ------------------------------------------------------------------ Stage 1: data audit
def audit_features(df, target, numeric_cols, group_cols, denom="Area", tol_r2=0.95, tol_cv=1e-3):
    """Return a table of audit findings.

    leakage       : log(1 + col/denom) explains log(1 + target) with R^2 >= tol_r2,
                    i.e. the target can be (approximately) recomputed from the column
    deterministic : col / denom is (near) constant inside every group of some key g
                    (max coefficient of variation < tol_cv), i.e. col = denom * f(g)
                    -> carries no information beyond denom and g
    """
    rows = []
    t = np.log1p(df[target].values)
    for c in numeric_cols:
        if c in (target, denom):
            continue
        r = np.log1p(df[c].values / df[denom].values)
        r2 = 1 - np.sum((t - r) ** 2) / np.sum((t - t.mean()) ** 2)
        rows.append(dict(column=c, test="target leakage (col/%s ~ %s)" % (denom, target),
                         statistic=float(r2), flagged=bool(r2 >= tol_r2)))
    for c in numeric_cols:
        if c in (target, denom):
            continue
        r = df[c] / df[denom]
        for g in group_cols:
            grp = r.groupby(df[g])
            cv = float((grp.std(ddof=0) / grp.mean().abs().replace(0, np.nan)).max())
            rows.append(dict(column=c, test="deterministic (col = %s x f(%s))" % (denom, g),
                             statistic=cv, flagged=bool(cv < tol_cv)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Stage 3: crop-conditioned LIME
class CropConditionedLIME:
    """LIME explainer whose perturbation statistics come only from training rows of one crop."""

    GRID = [(True, 0.25), (True, 0.5), (True, 0.75), (False, 0.25), (False, 0.5), (False, 0.75)]

    def __init__(self, X_train, crop_codes, feature_names, cat_idx, cat_names, num_samples=3000):
        self.X, self.codes = X_train, crop_codes
        self.fn, self.ci, self.cn, self.ns = feature_names, cat_idx, cat_names, num_samples
        self.cfg = {}

    def _explainer(self, crop, disc, kw, seed, conditioned=True):
        data = self.X[self.codes == crop] if conditioned else self.X
        return LimeTabularExplainer(data, mode="regression", feature_names=self.fn,
                                    categorical_features=self.ci, categorical_names=self.cn,
                                    discretize_continuous=disc, sample_around_instance=not disc,
                                    kernel_width=kw * np.sqrt(self.X.shape[1]), random_state=seed)

    def calibrate(self, crop, X_calib, predict_fn, conditioned=True, store=True):
        """Pick (discretise, kernel width) with the highest mean fidelity on calibration rows."""
        best, best_f = None, -np.inf
        for disc, kw in self.GRID:
            ex = self._explainer(crop, disc, kw, seed=0, conditioned=conditioned)
            f = np.mean([ex.explain_instance(x, predict_fn, num_features=len(self.fn),
                                             num_samples=self.ns).score for x in X_calib])
            if f > best_f:
                best, best_f = (disc, kw), f
        if store:
            self.cfg[crop] = best
        return best, best_f

    def explain_k(self, crop, x, predict_fn, K=10, conditioned=True, cfg=None):
        """Run LIME with K seeds. Returns (K x d weight matrix, K fidelity scores)."""
        disc, kw = cfg or self.cfg.get(crop, (True, 0.75))
        d = len(self.fn)
        W, S = np.zeros((K, d)), np.zeros(K)
        for s in range(K):
            e = self._explainer(crop, disc, kw, seed=s, conditioned=conditioned) \
                .explain_instance(x, predict_fn, num_features=d, num_samples=self.ns)
            for f, w in list(e.as_map().values())[0]:
                W[s, f] = w
            S[s] = e.score
        return W, S


# ------------------------------------------------------------------ Stage 4: consensus + gate
def topk_jaccard(W, k=3, exclude=()):
    keep = [j for j in range(W.shape[1]) if j not in exclude]
    tops = [set(np.array(keep)[np.argsort(-np.abs(w[keep]))[:k]]) for w in W]
    pairs = [(a, b) for a in range(len(tops)) for b in range(a + 1, len(tops))]
    return float(np.mean([len(tops[a] & tops[b]) / len(tops[a] | tops[b]) for a, b in pairs]))


def gate(W, S, tau_s=0.8, tau_f=0.25, exclude=()):
    """Consensus explanation + accept/reject decision."""
    stability = topk_jaccard(W, exclude=exclude)
    fidelity = float(np.mean(S))
    return dict(weights=W.mean(0), weights_sd=W.std(0), stability=stability, fidelity=fidelity,
                accepted=bool(stability >= tau_s and fidelity >= tau_f))


# ------------------------------------------------------------------ Stage 5: deletion faithfulness
def deletion_faithfulness(x, weights, predict_fn, pool, k=2, exclude=(), n_draws=50, rng=None):
    """|change in prediction| when the top-k vs bottom-k features (by |weight|) are resampled
    from `pool` (same-crop training rows). Returns (delta_top, delta_bottom)."""
    rng = rng or np.random.RandomState(0)
    keep = np.array([j for j in range(len(weights)) if j not in exclude])
    order = keep[np.argsort(-np.abs(weights[keep]))]
    base = predict_fn(x[None, :])[0]

    def delta(cols):
        Xp = np.repeat(x[None, :], n_draws, axis=0)
        rows = pool[rng.randint(0, len(pool), n_draws)]
        Xp[:, cols] = rows[:, cols]
        return float(np.mean(np.abs(predict_fn(Xp) - base)))

    return delta(order[:k]), delta(order[-k:])
