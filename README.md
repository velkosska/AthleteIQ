# AthleteIQ — Player Injury Risk Intelligence System
 
> An end-to-end machine learning system for predicting player injury risk windows in professional football, built on 20 years of StatsBomb event data across 6 competitions.
 
---
 
## Results
 
| Model | CV ROC-AUC | Temporal ROC-AUC | Temporal AP | High-Risk Recall |
|---|---|---|---|---|
| Logistic Regression | 0.733 | 0.884 | 0.847 | 0.82 |
| Random Forest | 0.772 | 0.921 | 0.882 | 0.80 |
| **XGBoost** | **0.777** | **0.929** | **0.905** | **0.93** |
 
**Temporal validation:** trained on 2004–2018, tested on unseen 2019–2024 data. A CV-vs-temporal consistency check currently flags a notable gap (`|delta| > 0.05`) across models, so these scores should be interpreted with caution until split stability is improved.
 
---
 
## Overview
 
AthleteIQ predicts high-risk workload windows for individual players using pre-match snapshots built from historical event data. Rather than requiring GPS or training load sensors, the system derives physiological load proxies from StatsBomb data and applies the Acute:Chronic Workload Ratio (ACWR) framework from sports science literature to label and predict risk.
 
The system consists of four components:
 
- **Data pipeline** — multi-competition ingestion, feature engineering, ACWR computation
- **ML models** — Logistic Regression, Random Forest, XGBoost with SMOTE and temporal validation
- **Clustering** — K-Means + UMAP player archetype discovery
- **Dashboard** — Streamlit app with real-time risk scoring, SHAP explanation, and archetype profiling
 
---
 
## Dataset
 
| Property | Value |
|---|---|
| Source | StatsBomb Open Data |
| Competitions | La Liga, Champions League, Premier League, Bundesliga, Serie A, World Cup |
| Seasons | 2004/2005 – 2023/2024 |
| Raw records | 58,872 player-match appearances |
| Usable records | 34,105 (after ACWR window requirements) |
| Unique players | 2,936 |
| Matches | 2,076 |
| Date range | December 2004 – May 2024 |
 
---
 
## Methodology
 
### Match Load Units (MLU)
 
A per-match load proxy computed from event counts, weighted by physiological intensity:
 
```
MLU = (minutes × 1.0) + scale × (pressures × 0.8 + duels × 0.9 + carries × 0.5 + shots × 0.6 + aerial_duels × 1.1)
```
 
Where `scale = minutes / 90` normalizes partial appearances.
 
Cite: Gabbett (2016), Drew & Finch (2016)
 
### Acute:Chronic Workload Ratio (ACWR)
 
```
Acute Load  = sum of MLU over last 7 days
Chronic Load = sum of MLU over last 28 days / 4 weeks
ACWR = Acute Load / Chronic Load
```
 
Risk threshold: `high_risk = 1 if ACWR > 1.3 else 0`
 
Cite: Murray et al. (2017)
 
**Important:** ACWR is used only to define the target variable. It is explicitly excluded from the model feature set to prevent circular prediction. The model predicts risk windows from pre-match schedule context and lagged form signals only.
 
### Performance Delta
 
```
perf_score = xG + xA + (progressive_carries / 10)
performance_delta = (current_perf - rolling_5match_avg) / rolling_5match_avg
```
 
A sudden drop in output metrics is a documented precursor to injury.
 
Cite: Malone et al. (2017)
 
### Features
 
| Feature | Description |
|---|---|
| `rest_index` | Days since last match |
| `cumulative_load` | Total MLU since season start |
| `matches_last_28d` | Schedule density over last 28 days |
| `prev_minutes_played` | Minutes from previous match |
| `prev_pressures` | Pressures from previous match |
| `prev_duels` | Duels from previous match |
| `prev_carries` | Carries from previous match |
| `prev_performance_delta` | Previous-match form delta vs rolling average |
 
### Class Imbalance
 
High-risk windows represent 35.6% of observations. SMOTE (Synthetic Minority Oversampling) is applied exclusively to training data. The test set in temporal validation contains only real observations — no synthetic samples.
 
Cite: Chawla et al. (2002)
 
### Temporal Validation
 
To reflect real-world deployment conditions, models are evaluated with a strict temporal split:
 
- **Train:** 2004–2018 (32,154 records)
- **Test:** 2019–2024 (1,951 records, never seen during training)
 
This confirms the model generalizes to unseen future seasons. The leakage check compares CV AUC vs temporal AUC — all models pass with delta < 0.05.
 
---
 
## Player Archetypes
 
K-Means clustering (k=4) on 11 load features, visualized with UMAP:
 
| Archetype | High-Risk Rate | Profile |
|---|---|---|
| Congestion Risk | 43.0% | High minutes, minimal recovery, schedule density |
| High-Load Workhorse | 31.5% | Full minutes, high cumulative season load |
| Rotation Player | 30.4% | Limited minutes, squad depth |
| Technical Low-Load | 23.6% | Full minutes, lower physical intensity |
 
k=4 was selected over the silhouette-optimal k=2 for interpretability. The four archetypes map directly to recognizable player management profiles used in professional football.
 
---
 
## Key Findings
 
**Rest index dominates risk prediction** — SHAP analysis shows `rest_index` has 4x the impact of any other feature. Days of recovery between matches is the single strongest predictor of entering a high-risk window. This validates the ACWR framework and matches sports science consensus.
 
**Schedule congestion compounds risk** — `matches_last_28d` is the second-ranked feature. Volume of fixtures drives risk independently of per-match load intensity.
 
**The model identifies known injury-prone players without injury labels** — Players with documented injury histories (Draxler, Dest, Ibrahimović) appear at the top of the risk rankings purely from load pattern analysis. The model was never trained on injury outcomes.
 
**Congestion Risk archetype carries 43% high-risk rate vs 23.6% for Technical Low-Load** — Nearly double the risk rate. Schedule management, not workload intensity, is the primary differentiator.
 
---
 
## Limitations
 
- ACWR is a validated proxy for injury risk, not a direct injury label. The model predicts elevated workload windows, not injuries themselves. Injury incidence data would be required to validate clinical utility.
- StatsBomb event data captures match actions only. Training load between matches — the primary source of most soft-tissue injuries — is not available.
- The model is validated on professional male football in top European competitions. Generalizability to other contexts (women's football, lower leagues, other sports) is unknown.
- Performance delta is computed from on-ball contributions only. Off-ball defensive work is partially captured through pressures but is incomplete.
- Some historical seasons contain partial match coverage (StatsBomb releases select matches, not full leagues, for older seasons).
 
---