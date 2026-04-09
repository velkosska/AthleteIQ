"""
=============================================================================
AthleteIQ — EDA
Run this separately after data_pipeline.py has produced the CSV.
=============================================================================

RUN:
    python eda.py

OUTPUTS (all saved to ./data/):
    eda_overview.png       — 6-panel feature distribution overview
    correlation_matrix.png — feature correlation heatmap
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')                                                     
import matplotlib.pyplot as plt
import seaborn as sns
import os

INPUT_FILE  = "./data/player_match_features.csv"
OUTPUT_PATH = "./data"

                                                                               
           
                                                                               

print("Loading data...")
df = pd.read_csv(INPUT_FILE)
print(f"   {len(df):,} records loaded")

                                                                               
                                                    
                                                                               

print("Generating feature distributions...")

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('AthleteIQ — Feature Distributions', fontsize=14, fontweight='bold')

                   
axes[0, 0].hist(df['acwr'].clip(0, 3), bins=50, color='#e74c3c', edgecolor='white', alpha=0.8)
axes[0, 0].axvline(x=1.3, color='black', linestyle='--', linewidth=2, label='High risk (1.3)')
axes[0, 0].axvline(x=0.8, color='gray',  linestyle='--', linewidth=1, label='Underload (0.8)')
axes[0, 0].set_title('ACWR Distribution')
axes[0, 0].set_xlabel('ACWR')
axes[0, 0].legend(fontsize=8)

                  
axes[0, 1].hist(df['mlu'].clip(0, 300), bins=50, color='#3498db', edgecolor='white', alpha=0.8)
axes[0, 1].set_title('Match Load Units (MLU)')
axes[0, 1].set_xlabel('MLU')

            
axes[0, 2].hist(df['rest_index'].dropna().clip(0, 30), bins=30,
                color='#2ecc71', edgecolor='white', alpha=0.8)
axes[0, 2].axvline(x=3, color='red', linestyle='--', label='3-day congestion')
axes[0, 2].set_title('Rest Index (days between matches)')
axes[0, 2].set_xlabel('Days')
axes[0, 2].legend(fontsize=8)

                   
axes[1, 0].hist(df['performance_delta'].dropna().clip(-2, 2), bins=50,
                color='#9b59b6', edgecolor='white', alpha=0.8)
axes[1, 0].axvline(x=0, color='black', linestyle='-', linewidth=1)
axes[1, 0].set_title('Performance Delta')
axes[1, 0].set_xlabel('PD (negative = underperforming)')

                       
season_risk = df.groupby('season_name')['high_risk'].mean() * 100
axes[1, 1].bar(range(len(season_risk)), season_risk.values,
               color='#e67e22', edgecolor='white', alpha=0.8)
axes[1, 1].set_xticks(range(len(season_risk)))
axes[1, 1].set_xticklabels(season_risk.index, rotation=45, ha='right', fontsize=8)
axes[1, 1].set_title('High Risk % by Season')
axes[1, 1].set_ylabel('% in high risk window')

                                   
sample = df.dropna(subset=['acwr', 'performance_delta']).sample(min(2000, len(df)), random_state=42)
colors = ['#e74c3c' if r == 1 else '#3498db' for r in sample['high_risk']]
axes[1, 2].scatter(sample['acwr'].clip(0, 3), sample['performance_delta'].clip(-2, 2),
                   c=colors, alpha=0.3, s=10)
axes[1, 2].axvline(x=1.3, color='black', linestyle='--', linewidth=1)
axes[1, 2].set_title('ACWR vs Performance Delta\n(red = high risk)')
axes[1, 2].set_xlabel('ACWR')
axes[1, 2].set_ylabel('Performance Delta')

plt.tight_layout()
out1 = os.path.join(OUTPUT_PATH, 'eda_overview.png')
plt.savefig(out1, dpi=150, bbox_inches='tight')
plt.close()
print(f"✅ Saved: {out1}")

                                                                               
                             
                                                                               

print("Generating correlation matrix...")

feature_cols = [
    'mlu', 'acute_load_7d', 'chronic_load_28d', 'acwr',
    'rest_index', 'cumulative_load', 'matches_last_28d',
    'performance_delta', 'minutes_played', 'high_risk'
]
existing_cols = [c for c in feature_cols if c in df.columns]
corr = df[existing_cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, square=True, linewidths=0.5)
plt.title('Feature Correlation Matrix', fontsize=13, fontweight='bold')
plt.tight_layout()
out2 = os.path.join(OUTPUT_PATH, 'correlation_matrix.png')
plt.savefig(out2, dpi=150, bbox_inches='tight')
plt.close()
print(f"✅ Saved: {out2}")

                                                                               
                                            
                                                                               

print("Generating player load ranking...")

top_players = (
    df.groupby('player_name')['cumulative_load']
    .max()
    .sort_values(ascending=False)
    .head(20)
)

plt.figure(figsize=(12, 6))
plt.barh(range(len(top_players)), top_players.values[::-1], color='#e74c3c', alpha=0.8)
plt.yticks(range(len(top_players)), top_players.index[::-1], fontsize=9)
plt.xlabel('Cumulative Season Load (MLU)')
plt.title('Top 20 Players by Cumulative Season Load', fontweight='bold')
plt.tight_layout()
out3 = os.path.join(OUTPUT_PATH, 'player_load_ranking.png')
plt.savefig(out3, dpi=150, bbox_inches='tight')
plt.close()
print(f"✅ Saved: {out3}")

                                                                               
                    
                                                                               

print("\n" + "=" * 50)
print("EDA Summary")
print("=" * 50)
print(f"Total records:       {len(df):,}")
print(f"Unique players:      {df['player_id'].nunique()}")
print(f"High risk records:   {df['high_risk'].sum():,} ({df['high_risk'].mean()*100:.1f}%)")
print(f"Avg ACWR:            {df['acwr'].mean():.3f}")
print(f"Avg rest index:      {df['rest_index'].mean():.1f} days")
print(f"Avg MLU per match:   {df['mlu'].mean():.1f}")
print(f"\nAll plots saved to {OUTPUT_PATH}/")