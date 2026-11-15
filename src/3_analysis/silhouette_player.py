import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import silhouette_score

PROCESSED = Path(__file__).resolve().parents[2] / "dataset" / "processed"
beh = pd.read_csv(PROCESSED / "behavior_features.csv")

parts = []
for tag in ("p1", "p2"):
    d = pd.DataFrame({
        "episode_id": beh["episode_id"],
        "seat": tag,
        "n_steps": np.log1p(beh["n_steps"]),
        "action_rate": beh[f"{tag}_action_rate"],
        "bench_fill_speed": beh[f"{tag}_bench_fill_speed"],
        "evolutions_max": beh[f"{tag}_evolutions_max"],
    })
    parts.append(d)
P = pd.concat(parts, ignore_index=True)

never = P["bench_fill_speed"] >= 0.3
print("Players:", len(P), "| never filled bench:", never.sum())

feats = ["n_steps", "action_rate", "bench_fill_speed", "evolutions_max"]
P_main = P[~never].reset_index(drop=True)
Xs = RobustScaler().fit_transform(P_main[feats])

print("\nk   inertia   silhouette (excluding never-filled-bench)")
for k in range(2, 10):
    sils, inertia = [], []
    for seed in range(5):
        km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(Xs)
        sils.append(silhouette_score(Xs, km.labels_))
        inertia.append(km.inertia_)
    print(f"{k}   {np.mean(inertia):8.0f}   {np.mean(sils):.3f}  (±{np.std(sils):.3f})")

for k in (2, 3, 4):
    labels = KMeans(n_clusters=k, random_state=0, n_init=10).fit_predict(Xs)
    print(f"\nk={k} sizes:", np.bincount(labels))
    print(P_main.groupby(labels)[feats].agg(["mean", "max"]).round(2).T)

print("\nbench_fill_speed quantiles:")
print(P_main["bench_fill_speed"].quantile([.5, .9, .95, .99, 1]).round(3))

for cut in (0.25, 0.3, 0.4):
    never = P["bench_fill_speed"] >= cut
    main = P[~never].reset_index(drop=True)
    Xs = RobustScaler().fit_transform(main[feats])
    labels = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(Xs)
    print(f"\ncutoff {cut}: removed {never.sum()}, sizes {np.bincount(labels)}")
    print(main.groupby(labels)[feats].mean().round(2))