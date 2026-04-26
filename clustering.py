import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.cluster       import KMeans
from sklearn.metrics       import silhouette_score
import umap.umap_ as umap

INPUT_FILE  = "./data/player_match_features.csv"
OUTPUT_PATH = "./outputs"
os.makedirs(OUTPUT_PATH, exist_ok=True)

CLUSTER_FEATURES = [
    'pressures',
    'duels',
    'carries',
    'minutes_played',
    'rest_index',
    'cumulative_load',
    'performance_delta',
    'matches_last_28d',
    'mlu',
    'acute_load_7d',
    'chronic_load_28d',
]

RANDOM_STATE = 42
N_CLUSTERS   = 4
USE_FIXED_K = False


def load_and_prepare():
    df       = pd.read_csv(INPUT_FILE)
    df_clean = df[CLUSTER_FEATURES + ['player_name', 'team_name', 'match_date',
                                       'season_name', 'high_risk']].dropna()

    X      = df_clean[CLUSTER_FEATURES].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"Records for clustering: {len(df_clean):,}")
    print(f"Features: {CLUSTER_FEATURES}")

    return df_clean, X_scaled


def find_optimal_clusters(X_scaled, max_k=8):
    print("\nFinding optimal number of clusters...")

    inertias    = []
    silhouettes = []
    k_range     = range(2, max_k + 1)

    for k in k_range:
        km  = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels, sample_size=2000,
                                            random_state=RANDOM_STATE))
        print(f"  k={k}  inertia={km.inertia_:.0f}  silhouette={silhouettes[-1]:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(list(k_range), inertias, 'o-', color='#e74c3c', linewidth=2)
    axes[0].set_xlabel('Number of Clusters (k)')
    axes[0].set_ylabel('Inertia')
    axes[0].set_title('Elbow Method', fontweight='bold')
    axes[0].grid(alpha=0.3)

    axes[1].plot(list(k_range), silhouettes, 'o-', color='#3498db', linewidth=2)
    axes[1].set_xlabel('Number of Clusters (k)')
    axes[1].set_ylabel('Silhouette Score')
    axes[1].set_title('Silhouette Scores', fontweight='bold')
    axes[1].grid(alpha=0.3)

    plt.suptitle('Optimal Cluster Selection', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, 'cluster_selection.png'), dpi=150, bbox_inches='tight')
    plt.close()

    best_k = list(k_range)[np.argmax(silhouettes)]
    print(f"\nBest k by silhouette: {best_k}")
    return best_k


def fit_kmeans(X_scaled, n_clusters):
    km     = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=20)
    labels = km.fit_predict(X_scaled)
    sil    = silhouette_score(X_scaled, labels, sample_size=2000, random_state=RANDOM_STATE)
    print(f"\nK-Means fitted: k={n_clusters}, silhouette={sil:.4f}")
    return km, labels


def evaluate_stability(X_scaled, n_clusters, seeds=(7, 21, 42, 84, 168)):
    scores = []
    for seed in seeds:
        km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=20)
        labels = km.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels, sample_size=2000, random_state=seed)
        scores.append(score)

    scores = np.array(scores)
    print(
        f"Stability check (silhouette across seeds): "
        f"mean={scores.mean():.4f}, std={scores.std(ddof=0):.4f}, "
        f"min={scores.min():.4f}, max={scores.max():.4f}"
    )


def fit_umap(X_scaled):
    print("Fitting UMAP (this takes ~30-60 seconds)...")
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=30,
        min_dist=0.1,
        metric='euclidean',
        random_state=RANDOM_STATE
    )
    embedding = reducer.fit_transform(X_scaled)
    print("UMAP complete.")
    return embedding


def label_archetypes(df_clean, labels):
    df_clean = df_clean.copy()
    df_clean['cluster'] = labels

    summary = df_clean.groupby('cluster')[CLUSTER_FEATURES].mean()
    print("\nCluster feature means:")
    print(summary.round(2).to_string())

    archetype_names = {}
    for c in range(labels.max() + 1):
        row = summary.loc[c]
        if row['minutes_played'] > 75 and row['cumulative_load'] > summary['cumulative_load'].mean():
            name = 'High-Load Workhorse'
        elif row['rest_index'] < summary['rest_index'].mean() and row['matches_last_28d'] > summary['matches_last_28d'].mean():
            name = 'Congestion Risk'
        elif row['minutes_played'] < 60:
            name = 'Rotation Player'
        else:
            name = 'Technical Low-Load'
        archetype_names[c] = name
        print(f"  Cluster {c} → {name}")

    df_clean['archetype'] = df_clean['cluster'].map(archetype_names)
    return df_clean, archetype_names


def plot_umap(embedding, df_clean, archetype_names):
    print("\nGenerating UMAP visualization...")

    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12',
              '#9b59b6', '#1abc9c', '#e67e22', '#34495e']

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle('AthleteIQ — Player Archetype Clustering (UMAP)', 
                 fontsize=14, fontweight='bold')

                                 
    for cluster_id, name in archetype_names.items():
        mask = df_clean['cluster'] == cluster_id
        axes[0].scatter(
            embedding[mask, 0], embedding[mask, 1],
            c=colors[cluster_id], label=name,
            alpha=0.5, s=8, linewidths=0
        )
    axes[0].set_title('Player Archetypes', fontweight='bold')
    axes[0].set_xlabel('UMAP Dimension 1')
    axes[0].set_ylabel('UMAP Dimension 2')
    axes[0].legend(fontsize=9, markerscale=3)
    axes[0].grid(alpha=0.2)

                                  
    risk_colors = ['#3498db', '#e74c3c']
    risk_labels = ['Low Risk', 'High Risk']
    for risk_val, color, label in zip([0, 1], risk_colors, risk_labels):
        mask = df_clean['high_risk'] == risk_val
        axes[1].scatter(
            embedding[mask, 0], embedding[mask, 1],
            c=color, label=label,
            alpha=0.4, s=8, linewidths=0
        )
    axes[1].set_title('High Risk Distribution', fontweight='bold')
    axes[1].set_xlabel('UMAP Dimension 1')
    axes[1].set_ylabel('UMAP Dimension 2')
    axes[1].legend(fontsize=9, markerscale=3)
    axes[1].grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, 'umap_clusters.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {OUTPUT_PATH}/umap_clusters.png")


def plot_archetype_profiles(df_clean, archetype_names):
    print("Generating archetype profile radar charts...")

    profile_features = [
        'minutes_played', 'pressures', 'duels', 'carries',
        'matches_last_28d', 'cumulative_load', 'rest_index'
    ]

    summary = df_clean.groupby('archetype')[profile_features].mean()

                                
    norm = (summary - summary.min()) / (summary.max() - summary.min())

    N      = len(profile_features)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']

    fig, axes = plt.subplots(1, len(archetype_names), figsize=(16, 4),
                              subplot_kw=dict(polar=True))

    if len(archetype_names) == 1:
        axes = [axes]

    for ax, (cluster_id, name), color in zip(axes, archetype_names.items(), colors):
        if name not in norm.index:
            continue

        values = norm.loc[name].tolist()
        values += values[:1]

        ax.plot(angles, values, color=color, linewidth=2)
        ax.fill(angles, values, color=color, alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(profile_features, size=7)
        ax.set_ylim(0, 1)
        ax.set_title(name, size=9, fontweight='bold', pad=15)
        ax.grid(alpha=0.3)

    plt.suptitle('Archetype Load Profiles', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, 'archetype_profiles.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {OUTPUT_PATH}/archetype_profiles.png")


def plot_risk_by_archetype(df_clean):
    print("Generating risk by archetype plot...")

    risk_by_arch = df_clean.groupby('archetype')['high_risk'].mean().sort_values(ascending=False) * 100

    plt.figure(figsize=(9, 5))
    bars = plt.bar(range(len(risk_by_arch)), risk_by_arch.values,
                   color=['#e74c3c', '#f39c12', '#3498db', '#2ecc71'][:len(risk_by_arch)],
                   alpha=0.85, edgecolor='white', linewidth=0.5)

    for bar, val in zip(bars, risk_by_arch.values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.xticks(range(len(risk_by_arch)), risk_by_arch.index, fontsize=10)
    plt.ylabel('High Risk Match %')
    plt.title('Injury Risk Rate by Player Archetype', fontweight='bold')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, 'risk_by_archetype.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {OUTPUT_PATH}/risk_by_archetype.png")


def save_player_archetypes(df_clean):
    out = df_clean.groupby('player_name').agg(
        archetype=('archetype', lambda x: x.mode()[0]),
        avg_risk=('high_risk', 'mean'),
        matches=('match_date', 'count'),
        avg_minutes=('minutes_played', 'mean'),
        avg_cumulative_load=('cumulative_load', 'mean'),
    ).round(3).sort_values('avg_risk', ascending=False)

    path = os.path.join(OUTPUT_PATH, 'player_archetypes.csv')
    out.to_csv(path)
    print(f"\nTop 10 highest risk players:")
    print(out.head(10).to_string())
    print(f"\nSaved: {path}")
    return out


if __name__ == "__main__":
    df_clean, X_scaled = load_and_prepare()

    best_k = find_optimal_clusters(X_scaled)
    selected_k = N_CLUSTERS if USE_FIXED_K else best_k
    if USE_FIXED_K and N_CLUSTERS != best_k:
        print(
            f"\nUsing fixed k={N_CLUSTERS} (silhouette-optimal is k={best_k}) "
            "for interpretability."
        )
    else:
        print(f"\nUsing k={selected_k} for final clustering.")

    km, labels = fit_kmeans(X_scaled, selected_k)
    evaluate_stability(X_scaled, selected_k)
    embedding                  = fit_umap(X_scaled)
    df_clean, archetype_names  = label_archetypes(df_clean, labels)

    plot_umap(embedding, df_clean, archetype_names)
    plot_archetype_profiles(df_clean, archetype_names)
    plot_risk_by_archetype(df_clean)
    player_archetypes = save_player_archetypes(df_clean)

    print(f"\nAll clustering outputs saved to {OUTPUT_PATH}/")
    print("Next: python app.py")