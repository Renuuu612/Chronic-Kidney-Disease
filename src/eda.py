"""
Exploratory Data Analysis (EDA) Module for Chronic Kidney Disease Dataset.
Generates all 8 required clinical EDA visualizations and saves high-resolution figures.
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from src.preprocessing import load_and_clean_raw_dataset, CKDDataProcessor

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
EDA_DIR = 'visualizations/eda'
os.makedirs(EDA_DIR, exist_ok=True)


def generate_all_eda():
    print("[EDA] Loading raw dataset for EDA...")
    X_raw, y_raw = load_and_clean_raw_dataset('dataset/kidney_disease.csv')
    df = X_raw.copy()
    df['ckd_target'] = y_raw

    # Palette
    palette = ['#2b6cb0', '#e53e3e']  # Blue for Not-CKD, Red/Coral for CKD
    colors_target = ['#3182ce', '#e53e3e']

    # 1. Target distribution pie chart
    plt.figure(figsize=(7, 7))
    target_counts = y_raw.value_counts().sort_index()
    labels = [f"Not CKD (0)\n{target_counts[0]} ({target_counts[0]/len(y_raw)*100:.1f}%)",
              f"CKD (1)\n{target_counts[1]} ({target_counts[1]/len(y_raw)*100:.1f}%)"]
    plt.pie(target_counts, labels=labels, autopct='%1.1f%%', startangle=140,
            colors=colors_target, explode=(0.04, 0.04), textprops={'fontsize': 12, 'weight': 'bold'},
            wedgeprops={'edgecolor': 'white', 'linewidth': 2})
    plt.title('Chronic Kidney Disease (CKD) Target Distribution (N=400)', fontsize=14, weight='bold', pad=15)
    plt.tight_layout()
    pie_path = os.path.join(EDA_DIR, 'target_distribution_pie.png')
    plt.savefig(pie_path, dpi=300)
    plt.close()
    print(f"[EDA] Saved: {pie_path}")

    # 2. Target distribution bar chart
    plt.figure(figsize=(7, 5))
    ax = sns.barplot(x=['Not CKD (Class 0)', 'CKD (Class 1)'], y=target_counts.values, palette=colors_target)
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())} patients\n({p.get_height()/len(y_raw)*100:.1f}%)",
                    (p.get_x() + p.get_width() / 2., p.get_height() / 2),
                    ha='center', va='center', fontsize=12, color='white', weight='bold')
    plt.title('Target Class Frequency Count (UCI CKD Dataset)', fontsize=13, weight='bold')
    plt.ylabel('Patient Count', fontsize=11)
    plt.xlabel('Diagnosis Classification', fontsize=11)
    plt.tight_layout()
    bar_path = os.path.join(EDA_DIR, 'target_distribution_bar.png')
    plt.savefig(bar_path, dpi=300)
    plt.close()
    print(f"[EDA] Saved: {bar_path}")

    # 3. Age distribution based on CKD status
    plt.figure(figsize=(9, 5))
    age_clean = pd.to_numeric(df['age'], errors='coerce')
    sns.kdeplot(data=df[df['ckd_target'] == 0], x=age_clean[df['ckd_target'] == 0],
                label='Not CKD (0)', color='#3182ce', fill=True, alpha=0.4, linewidth=2)
    sns.kdeplot(data=df[df['ckd_target'] == 1], x=age_clean[df['ckd_target'] == 1],
                label='CKD (1)', color='#e53e3e', fill=True, alpha=0.4, linewidth=2)
    plt.title('Patient Age Density Distribution by CKD Status', fontsize=13, weight='bold')
    plt.xlabel('Age (Years)', fontsize=11)
    plt.ylabel('Density', fontsize=11)
    plt.legend(title='Clinical Status', frameon=True)
    plt.tight_layout()
    age_path = os.path.join(EDA_DIR, 'age_distribution_ckd.png')
    plt.savefig(age_path, dpi=300)
    plt.close()
    print(f"[EDA] Saved: {age_path}")

    # 4. Blood pressure distribution
    plt.figure(figsize=(9, 5))
    bp_clean = pd.to_numeric(df['bp'], errors='coerce')
    sns.histplot(data=df, x=bp_clean, hue='ckd_target', palette=colors_target,
                 bins=15, kde=True, multiple='dodge', shrink=0.8)
    plt.title('Blood Pressure (BP) Distribution Across Cohorts (mmHg)', fontsize=13, weight='bold')
    plt.xlabel('Blood Pressure (mmHg)', fontsize=11)
    plt.ylabel('Patient Count', fontsize=11)
    plt.legend(title='Status', labels=['CKD (1)', 'Not CKD (0)'])
    plt.tight_layout()
    bp_path = os.path.join(EDA_DIR, 'blood_pressure_distribution.png')
    plt.savefig(bp_path, dpi=300)
    plt.close()
    print(f"[EDA] Saved: {bp_path}")

    # 5. Hemoglobin distribution
    plt.figure(figsize=(9, 5))
    hemo_clean = pd.to_numeric(df['hemo'], errors='coerce')
    sns.boxplot(data=df, x='ckd_target', y=hemo_clean, palette=colors_target)
    plt.xticks([0, 1], ['Not CKD (0)', 'CKD (1)'])
    plt.axhline(12.0, color='darkorange', linestyle='--', linewidth=1.5, label='Clinical Anemia Threshold (12 g/dL)')
    plt.title('Hemoglobin Level Comparison by CKD Status (g/dL)', fontsize=13, weight='bold')
    plt.xlabel('Clinical Status', fontsize=11)
    plt.ylabel('Hemoglobin (g/dL)', fontsize=11)
    plt.legend(loc='upper right')
    plt.tight_layout()
    hemo_path = os.path.join(EDA_DIR, 'hemoglobin_distribution.png')
    plt.savefig(hemo_path, dpi=300)
    plt.close()
    print(f"[EDA] Saved: {hemo_path}")

    # 6. Serum creatinine distribution
    plt.figure(figsize=(9, 5))
    sc_clean = pd.to_numeric(df['sc'], errors='coerce')
    sns.violinplot(data=df, x='ckd_target', y=sc_clean, palette=colors_target, inner='quartile')
    plt.xticks([0, 1], ['Not CKD (0)', 'CKD (1)'])
    plt.title('Serum Creatinine (mg/dL) Distribution Across Patient Groups', fontsize=13, weight='bold')
    plt.xlabel('Clinical Status', fontsize=11)
    plt.ylabel('Serum Creatinine (mg/dL)', fontsize=11)
    plt.tight_layout()
    sc_path = os.path.join(EDA_DIR, 'serum_creatinine_distribution.png')
    plt.savefig(sc_path, dpi=300)
    plt.close()
    print(f"[EDA] Saved: {sc_path}")

    # Preprocessed dataset with engineered features for correlations
    processor = CKDDataProcessor()
    X_proc = processor.fit_transform(X_raw)
    proc_df = X_proc.copy()
    proc_df['target_ckd'] = y_raw.values

    # 7. Correlation heatmap of numerical features
    plt.figure(figsize=(14, 11))
    num_sub = proc_df[['age', 'bp', 'sg', 'al', 'su', 'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo',
                       'pcv', 'wbcc', 'rbcc', 'kidney_function_score', 'combined_risk_index']]
    corr_matrix = num_sub.corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, vmin=-1, vmax=1, square=True, linewidths=0.5, cbar_kws={'shrink': 0.8})
    plt.title('Correlation Heatmap of Key Clinical & Engineered Features', fontsize=14, weight='bold', pad=12)
    plt.tight_layout()
    corr_path = os.path.join(EDA_DIR, 'correlation_heatmap_numerical.png')
    plt.savefig(corr_path, dpi=300)
    plt.close()
    print(f"[EDA] Saved: {corr_path}")

    # 8. Feature-versus-target correlation chart
    plt.figure(figsize=(10, 8))
    target_corrs = proc_df.corr()['target_ckd'].drop('target_ckd').sort_values()
    colors_bar = ['#2b6cb0' if c < 0 else '#e53e3e' for c in target_corrs.values]
    ax = target_corrs.plot(kind='barh', color=colors_bar, figsize=(10, 8))
    plt.axvline(0, color='black', linewidth=0.8, linestyle='--')
    plt.title('Feature Correlation with CKD Target (Pearson r)', fontsize=13, weight='bold')
    plt.xlabel('Pearson Correlation Coefficient (r)', fontsize=11)
    plt.ylabel('Features', fontsize=11)
    plt.grid(axis='x', linestyle=':', alpha=0.7)
    plt.tight_layout()
    f_target_path = os.path.join(EDA_DIR, 'feature_vs_target_correlation.png')
    plt.savefig(f_target_path, dpi=300)
    plt.close()
    print(f"[EDA] Saved: {f_target_path}")

    print("[EDA] All 8 EDA visualizations generated successfully!")

if __name__ == '__main__':
    generate_all_eda()
