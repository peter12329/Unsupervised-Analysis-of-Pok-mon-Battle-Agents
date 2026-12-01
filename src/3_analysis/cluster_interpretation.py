from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "dataset" / "processed"

df = pd.read_csv(PROCESSED / "clustered_battles.csv")

features = df.drop(columns=["episode_id", "winner_p1", "winner_p2", "cluster",
                             "p1_deckCount", "p2_deckCount",
                             "p1_prizes", "p2_prizes"])

X_scaled = pd.DataFrame(
    RobustScaler().fit_transform(features), columns=features.columns
)
X_scaled["cluster"] = df["cluster"].values

out_dir = ROOT / "outputs"
out_dir.mkdir(exist_ok=True)

# 1) PCA scatter
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X_scaled[features.columns])
print(f"PCA explained variance: {pca.explained_variance_ratio_.sum():.2%}")
fig, ax = plt.subplots(figsize=(9, 7))
for c in sorted(df["cluster"].unique()):
    m = (df["cluster"] == c).values
    ax.scatter(coords[m, 0], coords[m, 1], s=18, alpha=0.7,
               label=f"Cluster {c} (n={m.sum()})")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
ax.set_title("Battle Clusters (PCA 2D View)")
ax.legend()
plt.savefig(out_dir / "cluster_scatter.png", dpi=150, bbox_inches="tight")

# 2) Cluster profile heatmap (mean robust-scaled value per feature)
profile = X_scaled.groupby("cluster").mean()
profile.round(3).to_csv(out_dir / "cluster_profile.csv")
sizes = df["cluster"].value_counts().sort_index()

lim = max(np.abs(profile.values).max(), 0.1)
print(df['winner_p1'].value_counts())
fig, ax = plt.subplots(figsize=(11, 5))
im = ax.imshow(profile.values, cmap="coolwarm", vmin=-lim, vmax=lim, aspect="auto")
ax.set_xticks(range(len(profile.columns)))
ax.set_xticklabels(profile.columns, rotation=60, ha="right")
ax.set_yticks(range(len(profile.index)))
ax.set_yticklabels([f"Cluster {c} (n={sizes[c]})" for c in profile.index])
for i in range(profile.shape[0]):
    for j in range(profile.shape[1]):
        ax.text(j, i, f"{profile.values[i, j]:.1f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax, label="Mean Robust-Scaled Feature Value")
ax.set_title("Cluster Profiles")
plt.savefig(out_dir / "cluster_profile.png", dpi=150, bbox_inches="tight")

# 3) Winner leakage check
leak = pd.crosstab(df["cluster"], df["winner_p1"], normalize="index").round(2)
leak.columns = [f"p1_won={c}" for c in leak.columns]
leak["n"] = sizes
print(leak)
plt.show()

print(len(df))



#======================
#   profile player
#======================

OUTDIR = ROOT / "outputs" / "player"
OUTDIR.mkdir(parents=True, exist_ok=True)

df_player = pd.read_csv(PROCESSED / "player_clusters.csv")
feats = ["n_steps", "action_rate", "bench_fill_speed", "evolutions_max"]

# scale on the clustered players only, so the stalled group (-1) is shown against the same baseline
scaler = RobustScaler().fit(df_player.loc[df_player["cluster"] != -1, feats])
scaled = pd.DataFrame(scaler.transform(df_player[feats]), columns=feats)
scaled["cluster"] = df_player["cluster"].values

profile = scaled.groupby("cluster")[feats].mean()
sizes = df_player["cluster"].value_counts().sort_index()
profile.index = [f"Cluster {c} (n={sizes[c]})" if c != -1 else f"Stalled setup (n={sizes[c]})"
                 for c in profile.index]

fig, ax = plt.subplots(figsize=(8, 5))
im = ax.imshow(profile.values, cmap="coolwarm", vmin=-3, vmax=3, aspect="auto")
ax.set_xticks(range(len(feats)))
ax.set_xticklabels(feats, rotation=30, ha="right")
ax.set_yticks(range(len(profile)))
ax.set_yticklabels(profile.index)
for i in range(profile.shape[0]):
    for j in range(profile.shape[1]):
        ax.text(j, i, f"{profile.values[i, j]:.1f}", ha="center", va="center", fontsize=9)
fig.colorbar(im, label="Mean robust-scaled value")
ax.set_title("Player cluster profiles")
plt.tight_layout()
plt.savefig(OUTDIR / "player_cluster_profile.png", dpi=150)
print("Saved to", OUTDIR / "player_cluster_profile.png")
plt.show()
print(df_player.columns.tolist()); print(df_player.head(3))
