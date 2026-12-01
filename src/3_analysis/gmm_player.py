import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import adjusted_rand_score

K_COMPARE = 4   # same k as your k-means result

ROOT = Path(__file__).resolve().parents[2]
df = pd.read_csv(ROOT / "dataset" / "processed" / "player_clusters.csv")
feats = ["n_steps", "action_rate", "bench_fill_speed", "evolutions_max"]

main = df[df["cluster"] != -1].reset_index(drop=True)
Xs = RobustScaler().fit_transform(main[feats])

print("k   BIC (lower is better)")
for k in range(2, 10):
    gm = GaussianMixture(n_components=k, covariance_type="full",
                         random_state=0, n_init=5).fit(Xs)
    print(f"{k}   {gm.bic(Xs):10.0f}")

gm = GaussianMixture(n_components=K_COMPARE, covariance_type="full",
                     random_state=0, n_init=5).fit(Xs)
main["gmm"] = gm.predict(Xs)
probs = gm.predict_proba(Xs)
main["gmm_conf"] = probs.max(axis=1)

print(f"\nGMM k={K_COMPARE} sizes:", np.bincount(main["gmm"]))
print("\nMeans per GMM cluster:")
print(main.groupby("gmm")[feats].mean().round(2))
print("\nSeat split:")
print(pd.crosstab(main["gmm"], main["seat"]))
print(f"\nPlayers with confidence < 0.6 (mixed cases): {(main['gmm_conf'] < 0.6).mean():.1%}")
print(f"Adjusted Rand index vs k-means: {adjusted_rand_score(main['cluster'], main['gmm']):.3f}")