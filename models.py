import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.preprocessing   import StandardScaler
from sklearn.pipeline        import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics         import (
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve,
    classification_report, confusion_matrix,
    brier_score_loss
)
from sklearn.calibration     import calibration_curve
from imblearn.over_sampling  import SMOTE
from xgboost                 import XGBClassifier
import shap

INPUT_FILE  = "./data/player_match_features.csv"
OUTPUT_PATH = "./outputs"
os.makedirs(OUTPUT_PATH, exist_ok=True)

                                                                         
                                                     
                                                                    
FEATURES = [
    'rest_index',
    'cumulative_load',
    'matches_last_28d',
    'prev_minutes_played',
    'prev_pressures',
    'prev_duels',
    'prev_carries',
    'prev_performance_delta',
]

TARGET            = 'high_risk'
RANDOM_STATE      = 42
CV_FOLDS          = 5
TEMPORAL_CUTOFF   = '2019-01-01'


def load_data():
    df            = pd.read_csv(INPUT_FILE)
    df['match_date'] = pd.to_datetime(df['match_date'])
    missing_cols = [c for c in FEATURES if c not in df.columns]
    if missing_cols:
        raise ValueError(
            "Dataset is missing pre-match features: "
            f"{missing_cols}. Run `python data_pipeline.py` to regenerate `player_match_features.csv`."
        )
    df_model      = df[FEATURES + [TARGET, 'player_name', 'match_date', 'season_name']].dropna()
    X             = df_model[FEATURES].values
    y             = df_model[TARGET].values

    print(f"Records:   {len(df_model):,}")
    print(f"Low risk:  {(y == 0).sum():,} ({(y == 0).mean()*100:.1f}%)")
    print(f"High risk: {(y == 1).sum():,} ({(y == 1).mean()*100:.1f}%)")
    print(f"Date range: {df_model['match_date'].min().date()} -> {df_model['match_date'].max().date()}")

    return X, y, df_model


def apply_smote(X_train, y_train):
    smote        = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"SMOTE before: {(y_train==1).sum():,} positive / {(y_train==0).sum():,} negative")
    print(f"SMOTE after:  {(y_res==1).sum():,} positive / {(y_res==0).sum():,} negative")
    return X_res, y_res


def build_models():
    return {
        'Logistic Regression': Pipeline([
            ('scaler', StandardScaler()),
            ('clf',    LogisticRegression(
                class_weight='balanced',
                max_iter=1000,
                random_state=RANDOM_STATE
            ))
        ]),
        'Random Forest': RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=10,
            class_weight='balanced',
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        'XGBoost': XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=2.2,
            eval_metric='logloss',
            random_state=RANDOM_STATE,
            verbosity=0
        ),
    }


                                                                               
                                                          
                                                                    
                                                                               

def evaluate_models_cv(X, y, models, df_model):
    print("\n--- Time-Based Cross-Validation (Expanding Window) ---")
    # Keep strict chronology to avoid leakage across seasons/players.
    sorted_idx = np.argsort(df_model['match_date'].values)
    X_sorted = X[sorted_idx]
    y_sorted = y[sorted_idx]
    cv = TimeSeriesSplit(n_splits=CV_FOLDS)
    results = {}

    for name, model in models.items():
        print(f"Training: {name}")
        y_prob = np.zeros_like(y_sorted, dtype=float)

        for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X_sorted), start=1):
            print(f"  Fold {fold_idx}: train={len(train_idx):,}, test={len(test_idx):,}")
            X_train, y_train = X_sorted[train_idx], y_sorted[train_idx]
            X_test = X_sorted[test_idx]
            X_tr_res, y_tr_res = apply_smote(X_train, y_train)
            model.fit(X_tr_res, y_tr_res)
            y_prob[test_idx] = model.predict_proba(X_test)[:, 1]

        y_pred               = (y_prob >= 0.5).astype(int)
        fpr, tpr, _          = roc_curve(y_sorted, y_prob)
        precision, recall, _ = precision_recall_curve(y_sorted, y_prob)

        results[name] = {
            'y_prob':    y_prob,
            'y_pred':    y_pred,
            'roc_auc':   roc_auc_score(y_sorted, y_prob),
            'avg_prec':  average_precision_score(y_sorted, y_prob),
            'brier':     brier_score_loss(y_sorted, y_prob),
            'fpr':       fpr,
            'tpr':       tpr,
            'precision': precision,
            'recall':    recall,
            'y_true':    y_sorted,
        }

        print(f"  ROC-AUC:           {results[name]['roc_auc']:.4f}")
        print(f"  Average Precision: {results[name]['avg_prec']:.4f}")
        print(f"  Brier Score:       {results[name]['brier']:.4f}")

    return results


                                                                               
                                           
                                        
                                                                      
                                                                    
                                                                               

def evaluate_models_temporal(X, y, models, df_model):
    print("\n--- Temporal Validation (Train: 2004-2018 | Test: 2019-2024) ---")

    dates      = pd.to_datetime(df_model['match_date'].values)
    train_mask = dates < TEMPORAL_CUTOFF
    test_mask  = dates >= TEMPORAL_CUTOFF

    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    print(f"Train set: {train_mask.sum():,} records ({dates[train_mask].min().date()} -> {dates[train_mask].max().date()})")
    print(f"Test set:  {test_mask.sum():,} records ({dates[test_mask].min().date()} -> {dates[test_mask].max().date()})")
    print(f"Train high risk: {y_train.mean()*100:.1f}%")
    print(f"Test high risk:  {y_test.mean()*100:.1f}%")

    results = {}

    for name, model in models.items():
        print(f"\nTraining: {name}")

                                           
        X_tr_res, y_tr_res = apply_smote(X_train, y_train)

        model.fit(X_tr_res, y_tr_res)

        y_prob               = model.predict_proba(X_test)[:, 1]
        y_pred               = (y_prob >= 0.5).astype(int)
        fpr, tpr, _          = roc_curve(y_test, y_prob)
        precision, recall, _ = precision_recall_curve(y_test, y_prob)

        results[name] = {
            'y_prob':    y_prob,
            'y_pred':    y_pred,
            'roc_auc':   roc_auc_score(y_test, y_prob),
            'avg_prec':  average_precision_score(y_test, y_prob),
            'brier':     brier_score_loss(y_test, y_prob),
            'fpr':       fpr,
            'tpr':       tpr,
            'precision': precision,
            'recall':    recall,
        }

        print(f"  ROC-AUC:           {results[name]['roc_auc']:.4f}")
        print(f"  Average Precision: {results[name]['avg_prec']:.4f}")
        print(f"  Brier Score:       {results[name]['brier']:.4f}")

    return results, y_test


                                                                               
       
                                                                               

def plot_model_comparison(results, y, title_suffix='', filename='model_comparison.png'):
    colors = {
        'Logistic Regression': '#95a5a6',
        'Random Forest':       '#3498db',
        'XGBoost':             '#e74c3c',
    }

    fig = plt.figure(figsize=(18, 5))
    gs  = gridspec.GridSpec(1, 3, figure=fig)

    ax1 = fig.add_subplot(gs[0])
    ax1.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Random (AUC=0.50)')
    for name, res in results.items():
        ax1.plot(res['fpr'], res['tpr'], color=colors[name], linewidth=2,
                 label=f"{name} (AUC={res['roc_auc']:.3f})")
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title('ROC Curves', fontweight='bold')
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    ax2 = fig.add_subplot(gs[1])
    baseline = y.mean() if hasattr(y, 'mean') else np.mean(y)
    ax2.axhline(y=baseline, color='k', linestyle='--', alpha=0.4,
                label=f'No skill (P={baseline:.2f})')
    for name, res in results.items():
        ax2.plot(res['recall'], res['precision'], color=colors[name], linewidth=2,
                 label=f"{name} (AP={res['avg_prec']:.3f})")
    ax2.set_xlabel('Recall')
    ax2.set_ylabel('Precision')
    ax2.set_title('Precision-Recall Curves', fontweight='bold')
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    ax3 = fig.add_subplot(gs[2])
    x   = np.arange(len(results))
    w   = 0.25
    ax3.bar(x - w, [r['roc_auc']  for r in results.values()], width=w,
            label='ROC-AUC', color='#e74c3c', alpha=0.8)
    ax3.bar(x,     [r['avg_prec'] for r in results.values()], width=w,
            label='Avg Precision', color='#3498db', alpha=0.8)
    ax3.bar(x + w, [r['brier']    for r in results.values()], width=w,
            label='Brier (lower=better)', color='#2ecc71', alpha=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(list(results.keys()), rotation=15, ha='right', fontsize=8)
    ax3.set_title('Metric Comparison', fontweight='bold')
    ax3.legend(fontsize=8)
    ax3.grid(axis='y', alpha=0.3)
    ax3.set_ylim(0, 1)

    plt.suptitle(f'AthleteIQ — Model Evaluation {title_suffix}',
                 fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, filename), dpi=150, bbox_inches='tight')
    plt.close()


def plot_temporal_vs_cv(cv_results, temporal_results):
    """
    Side-by-side comparison of cross-validation vs temporal validation metrics.
    This is the key plot that demonstrates no leakage — if metrics are similar,
    the model generalizes honestly to unseen future data.
    """
    models     = list(cv_results.keys())
    cv_aucs    = [cv_results[m]['roc_auc']  for m in models]
    temp_aucs  = [temporal_results[m]['roc_auc']  for m in models]
    cv_aps     = [cv_results[m]['avg_prec'] for m in models]
    temp_aps   = [temporal_results[m]['avg_prec'] for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Cross-Validation vs Temporal Validation\n'
                 '(Train: 2004–2018 | Test: 2019–2024)',
                 fontsize=12, fontweight='bold')

    x = np.arange(len(models))
    w = 0.35

    axes[0].bar(x - w/2, cv_aucs,   width=w, label='Cross-Validation', color='#3498db', alpha=0.85)
    axes[0].bar(x + w/2, temp_aucs, width=w, label='Temporal Hold-Out', color='#e74c3c', alpha=0.85)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=15, ha='right', fontsize=9)
    axes[0].set_ylabel('ROC-AUC')
    axes[0].set_title('ROC-AUC Comparison', fontweight='bold')
    axes[0].set_ylim(0.5, 1.0)
    axes[0].legend(fontsize=9)
    axes[0].grid(axis='y', alpha=0.3)

    for i, (cv, temp) in enumerate(zip(cv_aucs, temp_aucs)):
        axes[0].text(i - w/2, cv   + 0.005, f'{cv:.3f}',   ha='center', fontsize=8)
        axes[0].text(i + w/2, temp + 0.005, f'{temp:.3f}', ha='center', fontsize=8)

    axes[1].bar(x - w/2, cv_aps,   width=w, label='Cross-Validation', color='#3498db', alpha=0.85)
    axes[1].bar(x + w/2, temp_aps, width=w, label='Temporal Hold-Out', color='#e74c3c', alpha=0.85)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, rotation=15, ha='right', fontsize=9)
    axes[1].set_ylabel('Average Precision')
    axes[1].set_title('Average Precision Comparison', fontweight='bold')
    axes[1].set_ylim(0.5, 1.0)
    axes[1].legend(fontsize=9)
    axes[1].grid(axis='y', alpha=0.3)

    for i, (cv, temp) in enumerate(zip(cv_aps, temp_aps)):
        axes[1].text(i - w/2, cv   + 0.005, f'{cv:.3f}',   ha='center', fontsize=8)
        axes[1].text(i + w/2, temp + 0.005, f'{temp:.3f}', ha='center', fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, 'temporal_vs_cv.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {OUTPUT_PATH}/temporal_vs_cv.png")


def plot_calibration(results, y, filename='calibration_plot.png'):
    colors = {
        'Logistic Regression': '#95a5a6',
        'Random Forest':       '#3498db',
        'XGBoost':             '#e74c3c',
    }

    plt.figure(figsize=(7, 6))
    plt.plot([0, 1], [0, 1], 'k--', label='Perfectly calibrated')
    for name, res in results.items():
        prob_true, prob_pred = calibration_curve(y, res['y_prob'], n_bins=10)
        plt.plot(prob_pred, prob_true, color=colors[name], marker='o',
                 linewidth=2, label=name)
    plt.xlabel('Mean Predicted Probability')
    plt.ylabel('Fraction of Positives')
    plt.title('Calibration Plot', fontweight='bold')
    plt.legend(fontsize=9)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, filename), dpi=150, bbox_inches='tight')
    plt.close()


def plot_confusion_matrices(results, y, filename='confusion_matrices.png'):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle('Confusion Matrices (threshold = 0.5)', fontweight='bold')

    for ax, (name, res) in zip(axes, results.items()):
        cm = confusion_matrix(y, res['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Low Risk', 'High Risk'],
                    yticklabels=['Low Risk', 'High Risk'])
        ax.set_title(name, fontsize=10)
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, filename), dpi=150, bbox_inches='tight')
    plt.close()


def train_final_model_and_shap(X, y):
    X_res, y_res = apply_smote(X, y)

    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=2.2,
        eval_metric='logloss',
        random_state=RANDOM_STATE,
        verbosity=0
    )
    xgb.fit(X_res, y_res)
    xgb.save_model(os.path.join(OUTPUT_PATH, 'xgb_model.json'))

    explainer   = shap.TreeExplainer(xgb)
    shap_values = explainer.shap_values(X)

    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_values, X, feature_names=FEATURES, show=False, plot_type='dot')
    plt.title('SHAP Feature Importance', fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, 'shap_summary.png'), dpi=150, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_values, X, feature_names=FEATURES, show=False, plot_type='bar')
    plt.title('SHAP Mean Absolute Feature Importance', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, 'shap_bar.png'), dpi=150, bbox_inches='tight')
    plt.close()

    highest_risk = np.argmax(xgb.predict_proba(X)[:, 1])
    explanation  = shap.Explanation(
        values=shap_values[highest_risk],
        base_values=explainer.expected_value,
        data=X[highest_risk],
        feature_names=FEATURES
    )

    plt.figure(figsize=(9, 5))
    shap.waterfall_plot(explanation, show=False)
    plt.title('SHAP Waterfall — Highest Risk Player', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, 'shap_waterfall.png'), dpi=150, bbox_inches='tight')
    plt.close()

    return xgb, shap_values


def save_results_summary(cv_results, temporal_results, y_cv, y_temporal):
    lines = [
        "=" * 60,
        "AthleteIQ - Model Results Summary",
        "=" * 60,
        "",
        "EVALUATION APPROACH",
        "Two validation methods used:",
        "  1. Time-based CV (expanding window) - leakage-safe evaluation",
        "  2. Temporal Hold-Out - train 2004-2018, test 2019-2024",
        "     This is the honest evaluation for time-series data.",
        "     If temporal AUC is close to CV AUC, the model",
        "     generalizes to unseen future seasons without leakage.",
        "",
        "NOTE ON TARGET VARIABLE",
        "  high_risk = 1 if ACWR > 1.3 (Murray et al. 2017)",
        "  ACWR is excluded from features to avoid circularity.",
        "  Model predicts risk from pre-match schedule context + lagged signals.",
        "=" * 60,
    ]

    for label, results, y in [
        ("CROSS-VALIDATION RESULTS", cv_results, y_cv),
        ("TEMPORAL HOLD-OUT RESULTS (2019-2024)", temporal_results, y_temporal),
    ]:
        lines += ["", label, "-" * 40]
        for name, res in results.items():
            lines += [
                f"\n{name}",
                f"  ROC-AUC:           {res['roc_auc']:.4f}",
                f"  Average Precision: {res['avg_prec']:.4f}",
                f"  Brier Score:       {res['brier']:.4f}",
                classification_report(
                    y, res['y_pred'],
                    target_names=['Low Risk', 'High Risk']
                )
            ]

    lines += [
        "",
        "CV-TEMPORAL CONSISTENCY CHECK",
    ]
    for name in cv_results:
        cv_auc   = cv_results[name]['roc_auc']
        temp_auc = temporal_results[name]['roc_auc']
        delta    = cv_auc - temp_auc
        abs_delta = abs(delta)
        verdict  = "PASS (|delta| < 0.05)" if abs_delta < 0.05 else "REVIEW (|delta| >= 0.05)"
        lines.append(
            f"  {name}: CV={cv_auc:.4f} | Temporal={temp_auc:.4f} | "
            f"Delta={delta:+.4f} | |Delta|={abs_delta:.4f} | {verdict}"
        )

    summary = "\n".join(lines)
    print(summary)

    with open(os.path.join(OUTPUT_PATH, 'results_summary.txt'), 'w', encoding='utf-8') as f:
        f.write(summary)


if __name__ == "__main__":
    X, y, df_model = load_data()
    models         = build_models()

    print("\n" + "=" * 60)
    print("Step 1: Cross-Validation")
    print("=" * 60)
    cv_results = evaluate_models_cv(X, y, models, df_model)

    print("\n" + "=" * 60)
    print("Step 2: Temporal Validation")
    print("=" * 60)
    temporal_results, y_temporal = evaluate_models_temporal(X, y, models, df_model)

    print("\n" + "=" * 60)
    print("Step 3: Plots")
    print("=" * 60)
    y_cv = next(iter(cv_results.values()))['y_true']
    plot_model_comparison(cv_results, y_cv,
                          title_suffix='(Cross-Validation)',
                          filename='model_comparison_cv.png')
    plot_model_comparison(temporal_results, y_temporal,
                          title_suffix='(Temporal Hold-Out 2019-2024)',
                          filename='model_comparison_temporal.png')
    plot_temporal_vs_cv(cv_results, temporal_results)
    plot_calibration(cv_results, y_cv,
                     filename='calibration_cv.png')
    plot_calibration(temporal_results, y_temporal,
                     filename='calibration_temporal.png')
    plot_confusion_matrices(cv_results, y_cv,
                            filename='confusion_matrices_cv.png')
    plot_confusion_matrices(temporal_results, y_temporal,
                            filename='confusion_matrices_temporal.png')

    print("\n" + "=" * 60)
    print("Step 4: Final Model + SHAP")
    print("=" * 60)
    xgb_model, shap_values = train_final_model_and_shap(X, y)

    save_results_summary(cv_results, temporal_results, y_cv, y_temporal)

    print(f"\nAll outputs saved to {OUTPUT_PATH}/")
    print("Next: python clustering.py")