import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests

# ----------------------------
# Config
# ----------------------------
path = '../../results/extra/per_story_emotions.csv'
output_dir = '../../results/extra/analysis'
means_dir = os.path.join(output_dir, 'sampling_means')
stats_dir = os.path.join(output_dir, 'summary')
raw_dir = os.path.join(output_dir, 'raw_distribution')
os.makedirs(means_dir, exist_ok=True)
os.makedirs(stats_dir, exist_ok=True)
os.makedirs(raw_dir, exist_ok=True)

# Bootstrap parameters
n = 1000   # subsample size per group for each bootstrap
B = 1000   # number of bootstrap replicates
rng = np.random.default_rng(42)  # reproducible

# ----------------------------
# Load + sanity checks
# ----------------------------
df = pd.read_csv(path)

# Identify emotion columns and coerce to numeric (fail fast if bad data)
emotion_cols = [c for c in df.columns if c != 'writer']
for c in emotion_cols:
    df[c] = pd.to_numeric(df[c], errors='raise')

print(f"Emotions: {', '.join(emotion_cols)}")

# Group handling: exactly two groups, one must be 'human'
groups = df['writer'].unique().tolist()
assert 'human' in groups and len(groups) == 2, \
    f"Expected exactly 2 groups including 'human'. Found: {groups}"
llm_label = [g for g in groups if g != 'human'][0]

# Data quality overview
missing = df.isnull().sum()
if missing.any():
    print("Missing values found:", missing[missing > 0].to_dict())
else:
    print("No missing values.")

ranges = {col: (df[col].min(), df[col].max()) for col in emotion_cols}
print("Value ranges:", ", ".join(f"{e}:[{mn}-{mx}]" for e, (mn, mx) in ranges.items()))

neg_counts = {col: (df[col] < 0).sum() for col in emotion_cols}
if any(neg_counts.values()):
    print("Negative values:", {e: c for e, c in neg_counts.items() if c > 0})
else:
    print("No negative values detected.")

# Extra QC printout (compact)
print("\n--- QC snapshot ---")
print(df.isnull().sum())
for emotion, (mn, mx) in ranges.items():
    print(f"{emotion}: min={mn}, max={mx}")
for emotion, cnt in neg_counts.items():
    print(f"{emotion} negative-count: {cnt}")
print("-------------------\n")

# ----------------------------
# Helpers
# ----------------------------
def hedges_g(x, y):
    """Hedges' g (bias-corrected Cohen's d)."""
    n1, n2 = len(x), len(y)
    s1, s2 = x.std(ddof=1), y.std(ddof=1)
    df_w = n1 + n2 - 2
    if df_w <= 0:
        return np.nan
    pooled_var = ((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / df_w
    pooled_sd = np.sqrt(pooled_var) if pooled_var > 0 else 0.0
    if pooled_sd == 0:
        d = np.inf
    else:
        d = (x.mean() - y.mean()) / pooled_sd
    J = 1 - (3 / (4 * df_w - 1)) if (4 * df_w - 1) > 0 else 1.0
    return d * J

def bootstrap_means(x, size, B, rng):
    """Return bootstrap distribution of the mean for array x."""
    return rng.choice(x, size=(B, size), replace=True).mean(axis=1)

def bootstrap_stat_ci(stat_samples, alpha=0.05):
    """Percentile CI for bootstrap samples of a statistic."""
    low = np.percentile(stat_samples, 100 * (alpha / 2))
    high = np.percentile(stat_samples, 100 * (1 - alpha / 2))
    return float(low), float(high)

# ----------------------------
# 1) Raw distributions (per emotion)
# ----------------------------
for emotion in emotion_cols:
    human = df[df.writer == 'human'][emotion].values
    llm   = df[df.writer == llm_label][emotion].values

    # Integer-aligned bins 0..85, with left margin; annotate overflow counts
    bins = np.arange(-0.5, 85.5, 1)
    overflow_h = int((human > 85).sum())
    overflow_l = int((llm   > 85).sum())

    plt.figure(figsize=(8, 6))
    plt.grid(True, which='major', linestyle='--', linewidth=0.5, alpha=0.7)
    plt.hist(human, bins=bins, alpha=0.6, label='Human', density=False)
    plt.hist(llm,   bins=bins, alpha=0.6, label=llm_label, density=False)
    plt.xlim(-2, 85)
    plt.xticks(np.arange(0, 86, 5))
    if overflow_h or overflow_l:
        plt.text(0.98, 0.95, f">{85}: H={overflow_h}, {llm_label[:10]}={overflow_l}",
                 transform=plt.gca().transAxes, ha='right', va='top', fontsize=9)

    plt.title(f'Raw Distribution of {emotion.capitalize()} Scores', fontsize=14, fontweight='bold')
    plt.xlabel('Score', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(raw_dir, f"{emotion}_raw_distribution.png"), dpi=300)
    plt.close()

# ----------------------------
# 2) Bootstrap, Welch t, effect sizes + CIs
# ----------------------------
rows = []
for emotion in emotion_cols:
    human = df[df.writer == 'human'][emotion].values
    llm   = df[df.writer == llm_label][emotion].values

    # Vectorized bootstrap for means
    b_mean_h = bootstrap_means(human, n, B, rng)
    b_mean_l = bootstrap_means(llm,   n, B, rng)

    # Plot sampling distributions
    plt.figure(figsize=(8, 6))
    plt.grid(True, which='major', linestyle='--', linewidth=0.5, alpha=0.7)
    plt.hist(b_mean_h, bins=30, density=True, alpha=0.6, label='Human means')
    plt.hist(b_mean_l, bins=30, density=True, alpha=0.6, label=f'{llm_label} means')
    plt.title(f'Sampling Distribution of the Mean: {emotion.capitalize()}', fontsize=14, fontweight='bold')
    plt.xlabel('Mean score', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(means_dir, f"{emotion}_means_hist.png"), dpi=300)
    plt.close()

    # Welch's t-test on full scores
    t_stat, p_val = ttest_ind(human, llm, equal_var=False)

    # Hedges' g on full scores
    g = hedges_g(human, llm)

    # Bootstrap CIs for group means and mean difference
    mean_h = float(human.mean())
    mean_l = float(llm.mean())
    sd_h   = float(human.std(ddof=1))
    sd_l   = float(llm.std(ddof=1))

    h_ci_lo, h_ci_hi = bootstrap_stat_ci(b_mean_h, alpha=0.05)
    l_ci_lo, l_ci_hi = bootstrap_stat_ci(b_mean_l, alpha=0.05)

    b_diff = b_mean_h - b_mean_l
    d_ci_lo, d_ci_hi = bootstrap_stat_ci(b_diff, alpha=0.05)
    diff_mean = float(mean_h - mean_l)

    # Bootstrap Hedges' g CI (compute g on bootstrap resamples)
    # Note: compute using the same bootstrap samples’ means & SDs per replicate.
    # For stability, re-sample raw arrays per replicate and compute g each time.
    # (This is heavier than re-using means, but aligns with the definition.)
    b_g = np.empty(B)
    for i in range(B):
        x = rng.choice(human, size=n, replace=True)
        y = rng.choice(llm,   size=n, replace=True)
        b_g[i] = hedges_g(x, y)
    g_ci_lo, g_ci_hi = bootstrap_stat_ci(b_g, alpha=0.05)

    rows.append({
        'emotion': emotion,
        't_stat': t_stat,
        'p_value': p_val,
        'hedges_g': g,
        'hedges_g_ci_low': g_ci_lo,
        'hedges_g_ci_high': g_ci_hi,
        'human_mean': mean_h,
        'human_mean_ci_low': h_ci_lo,
        'human_mean_ci_high': h_ci_hi,
        f'{llm_label}_mean': mean_l,
        f'{llm_label}_mean_ci_low': l_ci_lo,
        f'{llm_label}_mean_ci_high': l_ci_hi,
        'mean_diff_human_minus_llm': diff_mean,
        'mean_diff_ci_low': d_ci_lo,
        'mean_diff_ci_high': d_ci_hi,
        'human_sd': sd_h,
        f'{llm_label}_sd': sd_l,
        'n_human': int(len(human)),
        f'n_{llm_label}': int(len(llm))
    })

# ----------------------------
# 3) Multiple testing (Holm) + save
# ----------------------------
summary_df = pd.DataFrame(rows)
reject, p_adj, _, _ = multipletests(summary_df['p_value'], alpha=0.05, method='holm')
summary_df['p_adj_holm'] = p_adj
summary_df['reject_null_holm'] = reject

summary_path = os.path.join(stats_dir, 'distribution_stats_holm.csv')
summary_df.to_csv(summary_path, index=False)

print(f"Done.\n- Raw distributions: {raw_dir}\n- Sampling means: {means_dir}\n- Summary CSV (Holm + CIs): {summary_path}")



