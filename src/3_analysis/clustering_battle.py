from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import RobustScaler

N_CLUSTERS = 6
SEED = 42
DROP_COLS = ["episode_id", "winner_p1", "winner_p2",
             "p1_deckCount", "p2_deckCount",
             "p1_prizes", "p2_prizes"]

PROCESSED = Path(__file__).resolve().parents[2] / "dataset" / "processed"

df = pd.read_csv(PROCESSED / "final_battles.csv")
X_scaled = RobustScaler().fit_transform(df.drop(columns=DROP_COLS))

kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=SEED, n_init=10)
df["cluster"] = kmeans.fit_predict(X_scaled)

print(f"Scaler: RobustScaler   k = {N_CLUSTERS}")
print(df["cluster"].value_counts().sort_index())
print(f"Total battles: {len(df)}")

for name in ("clustered_battles.csv", f"clustered_battles_k{N_CLUSTERS}.csv"):
    df.to_csv(PROCESSED / name, index=False)
    print(f"Saved {PROCESSED / name}")
