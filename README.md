# AthleteIQ - Player Injury Risk Intelligence System
 
We built AthleteIQ to estimate when a football player is in a high-risk workload window using only historical match event data.

## Project Goal

Our goal was to answer this question:

**Can we detect risky workload patterns before a match using open football data?**

Instead of medical records or GPS data, we used StatsBomb events and engineered workload features.

## Dataset

- Source: StatsBomb Open Data
- Competitions: La Liga, Champions League, Premier League, Bundesliga, Serie A, World Cup
- Seasons: 2004/2005 to 2023/2024
- Raw records: 58,872 player-match appearances
- Usable records: 34,105
- Unique players: 2,936
- Matches: 2,076

## Method

### 1) Load proxy (MLU)

We created Match Load Units (MLU) as a per-match physical load proxy:

```text
MLU = (minutes * 1.0) + scale * (pressures * 0.8 + duels * 0.9 + carries * 0.5 + shots * 0.6 + aerial_duels * 1.1)
scale = minutes / 90
```

### 2) ACWR risk label

We computed:

```text
acute_load_7d
chronic_load_28d
acwr = acute / chronic
```

Then labeled:

```text
high_risk = 1 if acwr > 1.3 else 0
```

### 3) Features for ML prediction

Main predictive features include:

- `rest_index`
- `cumulative_load`
- `matches_last_28d`
- `prev_minutes_played`
- `prev_pressures`
- `prev_duels`
- `prev_carries`
- `prev_performance_delta`

### 4) Models

We trained and compared:

- Logistic Regression
- Random Forest
- XGBoost

For class imbalance, we used SMOTE only on training data.

### 5) Validation

We used player-based evaluation:

- GroupKFold cross-validation grouped by `player_name`
- Player hold-out split with GroupShuffleSplit (20% unseen players in test)
- No player overlap between train and test

This was done so evaluation reflects generalization to unseen players.

### 6) Robustness and academic checks

To strengthen reliability, we also added:

- Repeated player hold-out runs (5 repeats) with 95% confidence intervals for ROC-AUC and AP
- Robustness stress test (feature noise perturbation on unseen-player hold-out)
- Ablation study with XGBoost (full features vs removing key congestion/recovery features)

## Results

| Model | CV ROC-AUC | Player Hold-Out ROC-AUC | Player Hold-Out AP | High-Risk Recall |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.8895 | 0.8888 | 0.7832 | 0.85 |
| Random Forest | 0.9448 | 0.9478 | 0.8968 | 0.85 |
| **XGBoost** | **0.9562** | **0.9587** | **0.9281** | **0.94** |

XGBoost performed best overall, with the strongest ROC-AUC/AP and high recall on unseen players.

## Clustering and Archetypes

We also grouped players using K-Means on 11 workload-related features and visualized clusters with UMAP.

Pipeline:

1. Standardize features  
2. Find best `k` using elbow + silhouette  
3. Fit final K-Means  
4. Run a seed-based silhouette stability check  
5. Generate cluster visualizations and archetype profiles

Outputs are saved in `outputs/`:

- `cluster_selection.png`
- `umap_clusters.png`
- `archetype_profiles.png`
- `risk_by_archetype.png`
- `player_archetypes.csv`

## Run

From the project root:

```bash
python data_pipeline.py
python models.py
python clustering.py
```

Then run the app:

```bash
streamlit run app.py
```

## Reproducibility

- Random seed is fixed in training scripts (`RANDOM_STATE = 42`)
- Evaluation is grouped by player (`GroupKFold`, `GroupShuffleSplit`)
- Output artifacts are written to `outputs/`

## Team Note

We built this project as a full ML workflow: data engineering, model training, evaluation, explainability, and unsupervised profiling.  
The main idea is that recovery time and schedule congestion are strong signals for high-risk workload windows.