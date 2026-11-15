import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import RobustScaler

N_CLUSTERS = 4   # set to the best k from silhouette_player.py

PROCESSED = Path(__file__).resolve().parents[2] / "dataset" / "processed"
beh = pd.read_csv(PROCESSED / "behavior_features.csv")

parts = []
for tag in ("p1", "p2"):
    parts.append(pd.DataFrame({
        "episode_id": beh["episode_id"],
        "seat": tag,
        "n_steps": np.log1p(beh["n_steps"]),
        "action_rate": beh[f"{tag}_action_rate"],
        "bench_fill_speed": beh[f"{tag}_bench_fill_speed"],
        "evolutions_max": beh[f"{tag}_evolutions_max"],
    }))
P = pd.concat(parts, ignore_index=True)

feats = ["n_steps", "action_rate", "bench_fill_speed", "evolutions_max"]
never = P["bench_fill_speed"] >= 0.99

main = P[~never].reset_index(drop=True)
Xs = RobustScaler().fit_transform(main[feats])
main["cluster"] = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10).fit_predict(Xs)

stalled = P[never].copy()
stalled["cluster"] = -1

out = pd.concat([main, stalled], ignore_index=True)
out.to_csv(PROCESSED / "player_clusters.csv", index=False)

print("Cluster sizes (-1 = stalled setup):")
print(out["cluster"].value_counts().sort_index())
print("\nCluster means:")
print(out.groupby("cluster")[feats].mean().round(2))
print("\nSeat split:")
print(pd.crosstab(out["cluster"], out["seat"]))