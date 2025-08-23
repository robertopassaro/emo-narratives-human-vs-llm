#!/usr/bin/env python3
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
BASE_OUT = Path("../../results/exp2")
OBS_PATH = BASE_OUT / "observed_metrics.csv"
NULL_PATH = BASE_OUT / "null_draws.csv"
OUT_CSV  = BASE_OUT / "stats_min.csv"
PLOTS_DIR = BASE_OUT / "plots"

RANDOM_SEED = 42
DIFF_NULL_SAMPLES = 10000  # for empirical difference-of-nulls
# Only keep these metrics in the output & plots:
KEEP_METRICS = {"avg_clustering", "avg_shortest_path", "modularity"}
EXCLUDE_ALWAYS = {"network", "model", "version"}  # never treated as metrics

# Matplotlib defaults tuned for clarity
plt.rcParams.update({
    "figure.figsize": (7.0, 4.5),
    "axes.grid": True,
    "savefig.dpi": 200,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})
# ---------------------------------------


def assert_exists(p: Path, what: str):
    if not p.exists():
        raise FileNotFoundError(f"{what} not found at: {p}")


def choose_observed_rows(obs: pd.DataFrame) -> pd.DataFrame:
    """Prefer unweighted rows if 'version' exists; otherwise keep unique per network."""
    df = obs.copy()
    if "version" in df.columns:
        mask = df["version"].astype(str).str.lower() == "unweighted"
        if mask.any():
            df = df.loc[mask].copy()
    # keep first row per network
    out = []
    for net in ("human", "gpt-3.5"):
        sub = df.loc[df["network"].astype(str).str.lower() == net]
        if not sub.empty:
            out.append(sub.iloc[0])
    return pd.DataFrame(out)


def one_sample_t_p(obs_val: float, null_vals: np.ndarray) -> float:
    """Two-sided one-sample t-test p-value comparing obs_val to the null sample."""
    x = null_vals[np.isfinite(null_vals)]
    n = x.size
    if not np.isfinite(obs_val) or n < 2:
        return np.nan
    mean0 = float(np.mean(x))
    sd0 = float(np.std(x, ddof=1))
    if sd0 <= 0:
        # No variation -> if obs equals mean, p=1 else p≈0 (conservative fallback)
        return 1.0 if np.isclose(obs_val, mean0) else 0.0
    t_stat = (obs_val - mean0) / (sd0 / np.sqrt(n))
    df = n - 1
    p = 2.0 * (1.0 - student_t.cdf(abs(t_stat), df))
    return float(p)


def empirical_two_sided_p(x: float, samples: np.ndarray) -> float:
    """Two-sided empirical p with +1 correction."""
    s = samples[np.isfinite(samples)]
    n = s.size
    if n == 0 or not np.isfinite(x):
        return np.nan
    le = np.sum(s <= x)
    ge = np.sum(s >= x)
    p = 2.0 * min((le + 1) / (n + 1), (ge + 1) / (n + 1))
    return float(min(1.0, p))


def build_diff_of_nulls(null_h: np.ndarray, null_g: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """Sample with replacement to form distribution of (H - G)."""
    a = null_h[np.isfinite(null_h)]
    b = null_g[np.isfinite(null_g)]
    if a.size == 0 or b.size == 0:
        return np.array([])
    idx_a = rng.integers(0, a.size, size=n_draws)
    idx_b = rng.integers(0, b.size, size=n_draws)
    return a[idx_a] - b[idx_b]


def bh_fdr(p_series: pd.Series) -> pd.Series:
    """Benjamini–Hochberg across non-NaN p-values; preserve NaNs."""
    p = p_series.to_numpy()
    mask = np.isfinite(p)
    q = np.full_like(p, np.nan, dtype=float)
    if mask.sum() > 0:
        _, q_adj, _, _ = multipletests(p[mask], alpha=0.05, method="fdr_bh")
        q[mask] = q_adj
    return pd.Series(q, index=p_series.index)


# -------------------- PLOTTING --------------------
def plot_null_vs_obs(null_vals: np.ndarray, obs_val: float, metric: str, network: str,
                     p: float, q: float, outpath: Path):
    """Histogram of null distribution with observed value line.
       Legend and annotation are auto-placed on opposite sides to avoid overlap.
    """
    vals = null_vals[np.isfinite(null_vals)]
    plt.figure()
    if vals.size == 0:
        plt.text(0.5, 0.5, "No null data", ha="center", va="center")
    else:
        # Plot
        plt.hist(vals, bins=30, alpha=0.8, edgecolor="white", linewidth=0.6)
        if np.isfinite(obs_val):
            plt.axvline(obs_val, linestyle="--", linewidth=2, label=f"Observed = {obs_val:.4g}")

        # Decide sides based on where the observed value sits relative to the null range
        xmin, xmax = float(np.min(vals)), float(np.max(vals))
        xrng = max(xmax - xmin, 1e-12)
        rel = (float(obs_val) - xmin) / xrng  # 0:left, 1:right
        # If observed is on the left half, put legend right + annotation left; otherwise the opposite
        if rel <= 0.5:
            legend_loc = "upper right"; ann_xy = (0.02, 0.98); ann_ha = "left"
        else:
            legend_loc = "upper left";  ann_xy = (0.98, 0.98); ann_ha = "right"

        # Annotation
        mu = float(np.mean(vals)); sd = float(np.std(vals, ddof=1)) if vals.size > 1 else float("nan")
        txt = f"μ₀={mu:.4g}  σ₀={sd:.4g}\np={p:.3g}  q={q:.3g}"
        plt.gca().annotate(txt, xy=ann_xy, xycoords="axes fraction",
                           xytext=(0, -8), textcoords="offset points",
                           ha=ann_ha, va="top",
                           bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.5"))

        # Legend (inside, on the opposite side)
        plt.legend(loc=legend_loc, frameon=True)

    plt.title(f"{metric} — {network}: observed vs null")
    plt.xlabel(metric); plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def plot_diff_of_nulls(diff_nulls: np.ndarray, obs_diff: float, metric: str,
                       p: float, q: float, outpath: Path):
    """Histogram of (Human − GPT) difference-of-nulls with observed difference line.
       Legend and annotation auto-placed on opposite sides to avoid overlap.
    """
    vals = diff_nulls[np.isfinite(diff_nulls)]
    plt.figure()
    if vals.size == 0:
        plt.text(0.5, 0.5, "No diff-null data", ha="center", va="center")
    else:
        plt.hist(vals, bins=30, alpha=0.8, edgecolor="white", linewidth=0.6)
        if np.isfinite(obs_diff):
            plt.axvline(obs_diff, linestyle="--", linewidth=2, label=f"Observed Δ = {obs_diff:.4g}")

        xmin, xmax = float(np.min(vals)), float(np.max(vals))
        xrng = max(xmax - xmin, 1e-12)
        rel = (float(obs_diff) - xmin) / xrng
        if rel <= 0.5:
            legend_loc = "upper right"; ann_xy = (0.02, 0.98); ann_ha = "left"
        else:
            legend_loc = "upper left";  ann_xy = (0.98, 0.98); ann_ha = "right"

        mu = float(np.mean(vals)); sd = float(np.std(vals, ddof=1)) if vals.size > 1 else float("nan")
        txt = f"μΔ₀={mu:.4g}  σΔ₀={sd:.4g}\np={p:.3g}  q={q:.3g}"
        plt.gca().annotate(txt, xy=ann_xy, xycoords="axes fraction",
                           xytext=(0, -8), textcoords="offset points",
                           ha=ann_ha, va="top",
                           bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.5"))

        plt.legend(loc=legend_loc, frameon=True)

    plt.title(f"{metric}: Human − GPT difference vs diff-of-nulls")
    plt.xlabel("Difference"); plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

# -------------------------------------------------


def main():
    np.random.seed(RANDOM_SEED)

    # --- Load
    assert_exists(OBS_PATH, "observed_metrics.csv")
    assert_exists(NULL_PATH, "null_draws.csv")

    obs = pd.read_csv(OBS_PATH)
    nulls = pd.read_csv(NULL_PATH)

    # sanitize columns
    obs.columns = [c.strip() for c in obs.columns]
    nulls.columns = [c.strip() for c in nulls.columns]

    # select observed rows
    obs_sel = choose_observed_rows(obs)
    if obs_sel.empty:
        raise RuntimeError("No observed rows found for 'human' or 'gpt-3.5'.")

    # discover metrics from nulls, then keep only CC/ASPL/modularity
    metric_cols = [c for c in nulls.columns
                   if (c not in EXCLUDE_ALWAYS) and pd.api.types.is_numeric_dtype(nulls[c])]
    metric_cols = [m for m in metric_cols if m in KEEP_METRICS]
    if not metric_cols:
        raise RuntimeError("Could not find any of the required metrics "
                           f"in null_draws.csv: {sorted(KEEP_METRICS)}")

    # map observed per network
    obs_by_net = {}
    for net in ["human", "gpt-3.5"]:
        sub = obs_sel.loc[obs_sel["network"].astype(str).str.lower() == net]
        if sub.empty:
            raise RuntimeError(f"Observed row missing for '{net}'.")
        obs_by_net[net] = sub.iloc[0].to_dict()

    # split nulls
    null_h = nulls.loc[nulls["network"].astype(str).str.lower() == "human"]
    null_g = nulls.loc[nulls["network"].astype(str).str.lower() == "gpt-3.5"]
    if null_h.empty or null_g.empty:
        raise RuntimeError("Null draws missing for human or gpt-3.5.")

    rng = np.random.default_rng(RANDOM_SEED)

    # --- Compute stats
    rows = []
    # store obs diffs for plotting convenience
    per_metric_obs = {}

    for m in metric_cols:
        # Observed vs own null (one-sample t-test)
        p_h_obs = one_sample_t_p(float(obs_by_net["human"].get(m, np.nan)),
                                 null_h[m].to_numpy(dtype=float))
        p_g_obs = one_sample_t_p(float(obs_by_net["gpt-3.5"].get(m, np.nan)),
                                 null_g[m].to_numpy(dtype=float))

        # Human vs GPT observed (empirical difference-of-nulls)
        obs_h_val = float(obs_by_net["human"].get(m, np.nan))
        obs_g_val = float(obs_by_net["gpt-3.5"].get(m, np.nan))
        obs_diff = obs_h_val - obs_g_val
        diff_null = build_diff_of_nulls(null_h[m].to_numpy(dtype=float),
                                        null_g[m].to_numpy(dtype=float),
                                        DIFF_NULL_SAMPLES, rng)
        p_h_vs_g = empirical_two_sided_p(obs_diff, diff_null)

        rows.append(dict(
            metric=m,
            p_human_obs_vs_null=p_h_obs,
            p_gpt_obs_vs_null=p_g_obs,
            p_human_vs_gpt=p_h_vs_g,
            n_nulls_human=int(np.isfinite(null_h[m].to_numpy(dtype=float)).sum()),
            n_nulls_gpt=int(np.isfinite(null_g[m].to_numpy(dtype=float)).sum())
        ))

        per_metric_obs[m] = {
            "obs_h": obs_h_val, "obs_g": obs_g_val, "obs_diff": obs_diff
        }

    df = pd.DataFrame(rows)

    # FDR per family
    def _bh(series: pd.Series) -> pd.Series:
        p = series.to_numpy()
        mask = np.isfinite(p)
        q = np.full_like(p, np.nan, dtype=float)
        if mask.sum() > 0:
            _, q_adj, _, _ = multipletests(p[mask], alpha=0.05, method="fdr_bh")
            q[mask] = q_adj
        return pd.Series(q, index=series.index)

    df["q_human_obs_vs_null"] = _bh(df["p_human_obs_vs_null"])
    df["q_gpt_obs_vs_null"]   = _bh(df["p_gpt_obs_vs_null"])
    df["q_human_vs_gpt"]      = _bh(df["p_human_vs_gpt"])

    BASE_OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"[SAVE] Minimal stats saved to: {OUT_CSV}")

    # --- Plots ---
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Per-network null vs observed
    for m in metric_cols:
        # human
        null_vals_h = null_h[m].to_numpy(dtype=float)
        obs_h = per_metric_obs[m]["obs_h"]
        p_h = float(df.loc[df["metric"] == m, "p_human_obs_vs_null"].iloc[0])
        q_h = float(df.loc[df["metric"] == m, "q_human_obs_vs_null"].iloc[0])
        out_h = PLOTS_DIR / f"{m}_human_null_vs_obs.png"
        plot_null_vs_obs(null_vals_h, obs_h, m, "human", p_h, q_h, out_h)

        # gpt-3.5
        null_vals_g = null_g[m].to_numpy(dtype=float)
        obs_g = per_metric_obs[m]["obs_g"]
        p_g = float(df.loc[df["metric"] == m, "p_gpt_obs_vs_null"].iloc[0])
        q_g = float(df.loc[df["metric"] == m, "q_gpt_obs_vs_null"].iloc[0])
        out_g = PLOTS_DIR / f"{m}_gpt-3.5_null_vs_obs.png"
        plot_null_vs_obs(null_vals_g, obs_g, m, "gpt-3.5", p_g, q_g, out_g)

    # Between-network difference-of-nulls
    for m in metric_cols:
        diff_null = build_diff_of_nulls(null_h[m].to_numpy(dtype=float),
                                        null_g[m].to_numpy(dtype=float),
                                        DIFF_NULL_SAMPLES, np.random.default_rng(RANDOM_SEED))
        obs_diff = per_metric_obs[m]["obs_diff"]
        p = float(df.loc[df["metric"] == m, "p_human_vs_gpt"].iloc[0])
        q = float(df.loc[df["metric"] == m, "q_human_vs_gpt"].iloc[0])
        out = PLOTS_DIR / f"{m}_diff_of_nulls.png"
        plot_diff_of_nulls(diff_null, obs_diff, m, p, q, out)

    print(f"[PLOTS] Saved to: {PLOTS_DIR.resolve()}")
    print("[ALL DONE]")


if __name__ == "__main__":
    main()
