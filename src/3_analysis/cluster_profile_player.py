import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "dataset" / "processed"
OUTDIR = ROOT / "outputs" / "player"
OUTDIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(PROCESSED / "player_clusters.csv")
feats = ["n_steps", "action_rate", "bench_fill_speed", "evolutions_max"]

# scale on the clustered players only, so the stalled group (-1) is shown against the same baseline
scaler = RobustScaler().fit(df.loc[df["cluster"] != -1, feats])
scaled = pd.DataFrame(scaler.transform(df[feats]), columns=feats)
scaled["cluster"] = df["cluster"].values

profile = scaled.groupby("cluster")[feats].mean()
sizes = df["cluster"].value_counts().sort_index()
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
