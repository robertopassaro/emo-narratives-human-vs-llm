import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
from scipy.stats import ttest_ind


# Paths
INPUT_CSV = "per_story_z-scores.csv"
OUTPUT_ROOT = "../../exp1/analysis"
SUMMARY_DIR = os.path.join(OUTPUT_ROOT, "summary")
PLOTS_DIR = os.path.join(OUTPUT_ROOT, "z-score-means")
CI_PLOTS_DIR = os.path.join(OUTPUT_ROOT, "z-plots")

# Create output dirs
os.makedirs(SUMMARY_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(CI_PLOTS_DIR, exist_ok=True)


# Load data
df = pd.read_csv(INPUT_CSV)
# Identify emotion columns
emotions = [c for c in df.columns if c not in ("writer", "story_id")]

# Writer groups (stable order)
groups = list(pd.Index(df["writer"].unique()))


# Summary statistics
z_crit = norm.ppf(0.975)
records = []
for group in groups:
    sub = df[df["writer"] == group]
    n = len(sub)
    if n == 0:
        continue
    se = 1 / np.sqrt(n)
    for emo in emotions:
        vals = sub[emo].dropna().values
        if vals.size == 0:
            mean_observed = np.nan
            ci_lower = np.nan
            ci_upper = np.nan
            p_unc = np.nan
        else:
            mean_observed = float(np.mean(vals))
            ci_lower = mean_observed - z_crit * se
            ci_upper = mean_observed + z_crit * se
            z_stat = mean_observed / se
            p_unc = 2 * (1 - norm.cdf(abs(z_stat)))
        records.append({
            "group": group,
            "emotion": emo,
            "mean_observed": mean_observed,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "p_unc": p_unc,
        })

summary_df = pd.DataFrame(records)
mask_valid = summary_df["p_unc"].notna()
p_adj = np.full(len(summary_df), np.nan)
if mask_valid.any():
    p_adj[mask_valid.values] = multipletests(summary_df.loc[mask_valid, "p_unc"], method="fdr_bh")[1]
summary_df["p_adj"] = p_adj

alpha = 0.05
summary_df["valence"] = summary_df.apply(
    lambda row: (
        "positive" if (pd.notna(row["p_adj"]) and row["p_adj"] < alpha and row["mean_observed"] > 0) else
        ("negative" if (pd.notna(row["p_adj"]) and row["p_adj"] < alpha and row["mean_observed"] < 0) else
         "none")
    ), axis=1
)

final_df = summary_df[["group", "emotion", "mean_observed", "ci_lower", "ci_upper", "p_adj", "valence"]]
out_csv = os.path.join(SUMMARY_DIR, "mean_z.csv")
final_df.to_csv(out_csv, index=False)
print(f"Saved summary to {out_csv}")


# Plot z-score distributions
bins = 30
colors = {groups[i]: f"C{i}" for i in range(len(groups))}
for emo in emotions:
    plt.figure(figsize=(8, 6))
    for grp in groups:
        data = df[df["writer"] == grp][emo].dropna()
        if data.empty:
            continue
        mean_val = data.mean()
        plt.hist(data, bins=bins, density=True, alpha=0.5, label=grp, color=colors[grp])
        plt.axvline(mean_val, linestyle="--", linewidth=2, color=colors[grp])
    plt.title(f"Raw Z-Score Distribution: {emo.capitalize()}")
    plt.xlabel("Z-score")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, f"{emo}_raw_zscore_dist.png"))
    plt.close()


# Cleveland dot plot with 95% CIs
preferred_emotion_order = ['anger', 'trust', 'surprise', 'disgust', 'joy', 'sadness', 'fear', 'anticipation']
emotion_order = [e for e in preferred_emotion_order if e in emotions]
if not emotion_order:
    emotion_order = list(emotions)

preferred_groups = ['human', 'gpt-3.5']

pivot_mean = final_df.pivot(index='emotion', columns='group', values='mean_observed').reindex(emotion_order)
pivot_low = final_df.pivot(index='emotion', columns='group', values='ci_lower').reindex(emotion_order)
pivot_high = final_df.pivot(index='emotion', columns='group', values='ci_upper').reindex(emotion_order)

groups_order = [g for g in preferred_groups if g in pivot_mean.columns] + [g for g in pivot_mean.columns if g not in preferred_groups]

color_map = {'human': '#1f77b4', 'gpt-3.5': '#ff7f0e'}
marker_map = {'human': 'o', 'gpt-3.5': 's'}
label_map  = {'human': 'Human', 'gpt-3.5': 'GPT-3.5'}

y = np.arange(len(pivot_mean.index))

plt.figure(figsize=(12, 6))
ax = plt.gca()
ax.axvline(0, color='0.6', linewidth=1, linestyle='--', zorder=0)

for j, g in enumerate(groups_order):
    xs = pivot_mean[g].values
    lows = pivot_low[g].values
    highs = pivot_high[g].values
    left_err  = np.abs(xs - lows)
    right_err = np.abs(highs - xs)
    ax.errorbar(xs, y, xerr=[left_err, right_err], fmt=marker_map.get(g, 'o'),
                mfc=color_map.get(g), mec='white', ecolor=color_map.get(g),
                elinewidth=1.5, capsize=4, ms=6, zorder=2, label=label_map.get(g, g))

if len(groups_order) >= 2:
    a = pivot_mean[groups_order[0]].values
    b = pivot_mean[groups_order[1]].values
    for yi, (x0, x1) in enumerate(zip(a, b)):
        if np.isfinite(x0) and np.isfinite(x1):
            ax.plot([x0, x1], [yi, yi], color='0.85', linewidth=1, zorder=1)

ax.set_yticks(y)
ax.set_yticklabels(pivot_mean.index, fontsize=11)
ax.invert_yaxis()
ax.set_xlabel('Mean z-score (±95% CI)', fontsize=12)
ax.set_title('Mean z-score by Emotion and Group', fontsize=13)
ax.legend(frameon=False, ncol=min(len(groups_order), 3))
ax.grid(axis='x', linestyle=':', linewidth=0.8, alpha=0.6)

finite_bounds = np.concatenate([pivot_low.values[np.isfinite(pivot_low.values)], pivot_high.values[np.isfinite(pivot_high.values)], [0]])
m = float(np.max(np.abs(finite_bounds))) if finite_bounds.size else 1.0
if not np.isfinite(m) or m == 0:
    m = 0.5
ax.set_xlim(-1.15*m, 1.15*m)

plt.tight_layout()
final_plot = os.path.join(CI_PLOTS_DIR, 'all_group_emotions.png')
plt.savefig(final_plot, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved Cleveland dot plot with CIs to {final_plot}")


# --- Between-group Welch's t-tests ---
between_records = []
for emo in emotions:
    human_vals = df[df["writer"] == "human"][emo].dropna()
    gpt_vals   = df[df["writer"] == "gpt-3.5"][emo].dropna()
    if human_vals.empty or gpt_vals.empty:
        continue
    t_stat, p_val = ttest_ind(human_vals, gpt_vals, equal_var=False)
    mean_diff = gpt_vals.mean() - human_vals.mean()
    between_records.append({
        "emotion": emo,
        "human_mean": human_vals.mean(),
        "gpt3.5_mean": gpt_vals.mean(),
        "mean_diff": mean_diff,
        "t_stat": t_stat,
        "p_unc": p_val
    })

between_df = pd.DataFrame(between_records)

# Apply FDR correction
p_adj = multipletests(between_df["p_unc"], method="fdr_bh")[1]
between_df["p_adj"] = p_adj

# Save analysis
between_csv = os.path.join(SUMMARY_DIR, "between_group_stats.csv")
between_df.to_csv(between_csv, index=False)
print(f"Saved between-group stats to {between_csv}")