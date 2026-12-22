# Cluster validation (k=6, scaler=robust, 1713 battles)

## Verdict (rules of thumb)
- Stable: other seeds and samples reproduce the clusters well.
- The clusters say little about the winner.
- The clustering survives dropping the leaking columns (ARI 0.5 or more).

## Stability (ARI against the reference clustering)
```
             mean    std    min
check                          
80% sample  0.783  0.200  0.389
other seed  0.971  0.015  0.950
```

## Leakage candidates
```
      feature   auc  strength
        round 0.798     0.596
    p1_prizes 0.210     0.579
battle_length 0.756     0.513
    p2_active 0.290     0.420
   p2_discard 0.698     0.395
    p2_prizes 0.688     0.377
     p2_bench 0.342     0.316
 p2_deckCount 0.378     0.245
 p1_handCount 0.598     0.195
     p1_bench 0.591     0.181
```
Treated as leaking: ['round', 'p1_prizes', 'battle_length']

## Clusters vs winner
```
         battles  p1_win_rate
cluster                      
0            183        0.814
1            522        0.580
2             89        0.719
3            430        0.712
4            157        0.408
5            332        0.973
```
NMI with the winner: 0.071 (without leaking columns: 0.065)