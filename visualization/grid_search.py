#!/usr/bin/env python3
"""
Figures of the grid search (step 04: 324 configurations, 5,000-document subset; u_mass coherence
reported as a fifth metric).

Figures:
  1. fig_grid_search_summary_table.png    - descriptive statistics of all configurations (Table 1)
  2. fig_grid_search_correlation.png      - Pearson correlation hyperparameters x metrics (Figure 3)
  3. fig_grid_search_marginal_effects.png - for every hyperparameter (columns) and metric (rows),
     distribution of the scores of all configurations at each hyperparameter value (box + points),
     mean trend line, selected configuration highlighted (Supplementary Figure S3).
Tables:
  grid_search_summary_stats.csv (Table 1), grid_search_correlation.csv, grid_search_marginal_means.csv,
  selected_vs_published.csv (selected configuration = published configuration, rank 1)

Input: grid_search_results_ranked.csv of step 04 (rank 1 = selected configuration).
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PARAMS = ['min_df', 'max_df', 'n_neighbors', 'n_components', 'min_cluster_size', 'min_samples']
PARAM_LABELS = {
    'min_df': 'Min Document Frequency', 'max_df': 'Max Document Frequency',
    'n_neighbors': 'UMAP N Neighbors', 'n_components': 'UMAP N Components',
    'min_cluster_size': 'HDBSCAN Min Cluster Size', 'min_samples': 'HDBSCAN Min Samples'}
METRIC_LABELS = {
    'silhouette': 'Silhouette', 'coherence_c_npmi': 'Coherence (c_NPMI)',
    'coherence_u_mass': 'Coherence (u_mass)', 'diversity': 'Diversity', 'coverage': 'Coverage'}
COUNT_LABELS = {'n_topics': 'Number of topics', 'outliers': 'Number of outliers'}
PUBLISHED = {'min_df': 0.003, 'max_df': 0.8, 'n_neighbors': 5, 'n_components': 10,
             'min_cluster_size': 15, 'min_samples': 10}


def configure_logging(log_file: Path) -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file)])
    return logging.getLogger(__name__)


def save(fig, output_dir: Path, name: str, logger: logging.Logger):
    for ext in ('png',):
        p = output_dir / f'{name}.{ext}'
        fig.savefig(p, dpi=300, bbox_inches='tight')
        logger.info(f'Saved: {p}')
    plt.close(fig)


def create_summary_statistics(df, metrics, output_dir, logger):
    cols = metrics + ['n_topics', 'outliers']
    stats = pd.DataFrame({
        'Metric': [METRIC_LABELS.get(m, {'n_topics': 'Number of topics', 'outliers': 'Number of outliers'}.get(m, m)) for m in cols],
        'Min': [df[m].min() for m in cols], 'Max': [df[m].max() for m in cols],
        'Mean': [df[m].mean() for m in cols], 'Median': [df[m].median() for m in cols],
        'Std': [df[m].std() for m in cols], 'Best_Config_Value': [df.iloc[0][m] for m in cols]}).round(3)
    stats.to_csv(output_dir / 'grid_search_summary_stats.csv', index=False)
    fig, ax = plt.subplots(figsize=(14, 6.5))
    ax.axis('off')
    table = ax.table(cellText=stats.values, colLabels=stats.columns, cellLoc='center', loc='center',
                     colWidths=[0.22] + [0.13] * (len(stats.columns) - 1))
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    for i in range(len(stats.columns)):
        table[(0, i)].set_facecolor('#4472C4')
        table[(0, i)].set_text_props(weight='bold', color='white')
    for i in range(2, len(stats) + 1, 2):
        for j in range(len(stats.columns)):
            table[(i, j)].set_facecolor('#E7E6E6')
    plt.title(f'Grid Search Summary Statistics\nAll {len(df)} Configurations', fontsize=14, fontweight='bold', pad=20)
    save(fig, output_dir, 'fig_grid_search_summary_table', logger)
    return stats


def create_correlation_matrix(df, metrics, output_dir, logger):
    corr = pd.DataFrame([[df[p].corr(df[m]) for m in metrics] for p in PARAMS], index=PARAMS, columns=metrics)
    corr.to_csv(output_dir / 'grid_search_correlation.csv')
    fig, ax = plt.subplots(figsize=(11, 8))
    sns.heatmap(corr, annot=True, fmt='.3f', cmap='RdBu_r', center=0, linewidths=1, vmin=-1, vmax=1,
                cbar_kws={'label': 'Correlation Coefficient', 'shrink': 0.9}, ax=ax)
    ax.set_title('Correlation: Hyperparameters vs. Metrics\nHow each hyperparameter affects each evaluation metric',
                 fontsize=13, fontweight='bold', pad=20)
    ax.set_yticklabels([PARAM_LABELS[p] for p in PARAMS], rotation=0, fontsize=10, va='center')
    ax.set_xticklabels([METRIC_LABELS[m] for m in metrics], rotation=45, ha='right', fontsize=10)
    fig.text(0.5, 0.02, 'Interpretation: Red (positive) = ↑ parameter → ↑ metric  |  '
             'Blue (negative) = ↑ parameter → ↓ metric  |  White (near 0) = Little correlation',
             ha='center', va='bottom', fontsize=9,
             bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', edgecolor='black', alpha=0.9))
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    save(fig, output_dir, 'fig_grid_search_correlation', logger)


def create_marginal_effects(df, metrics, output_dir, logger, name='fig_grid_search_marginal_effects',
                            title='effect of each hyperparameter on the evaluation metrics'):
    best = df.iloc[0]
    is_pub = np.logical_and.reduce([np.isclose(df[p], v) for p, v in PUBLISHED.items()])
    pub = df[is_pub].iloc[0] if is_pub.any() else None
    pub_differs = pub is not None and pub.name != best.name
    penal = df['coverage'] < 0.6
    rng = np.random.default_rng(0)
    nr, nc = len(metrics), len(PARAMS)
    fig, axes = plt.subplots(nr, nc, figsize=(2.6 * nc + 1, 2.3 * nr + 1), sharey='row', squeeze=False)
    rows = []
    for i, m in enumerate(metrics):
        for j, p in enumerate(PARAMS):
            ax = axes[i, j]
            vals = sorted(df[p].unique())
            pos = {v: k for k, v in enumerate(vals)}
            data = [df.loc[df[p] == v, m].dropna().values for v in vals]
            ax.boxplot(data, positions=range(len(vals)), widths=0.55, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor='#DCE6F2', edgecolor='#4472C4', linewidth=0.9),
                       medianprops=dict(color='#4472C4', linewidth=1.4),
                       whiskerprops=dict(color='#4472C4', linewidth=0.9), capprops=dict(color='#4472C4', linewidth=0.9))
            x = df[p].map(pos).values + rng.uniform(-0.18, 0.18, len(df))
            ax.scatter(x[~penal], df.loc[~penal, m], s=5, color='#7F7F7F', alpha=0.45, linewidths=0, zorder=2)
            if penal.any():
                ax.scatter(x[penal], df.loc[penal, m], s=8, marker='x', color='#BFBFBF', linewidths=0.6, zorder=2)
            means = [d.mean() if len(d) else np.nan for d in data]
            ax.plot(range(len(vals)), means, '-o', color='#203864', markersize=3.5, linewidth=1.2, zorder=3)
            ax.scatter(pos[best[p]], best[m], marker='*', s=150, color='#C00000', edgecolor='black',
                       linewidths=0.5, zorder=5)
            if pub_differs:
                ax.scatter(pos[pub[p]], pub[m], marker='D', s=45, color='#FFC000', edgecolor='black',
                           linewidths=0.5, zorder=4)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([f'{v:g}' for v in vals], fontsize=8)
            ax.tick_params(axis='y', labelsize=8)
            ax.grid(True, axis='y', alpha=0.3)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(PARAM_LABELS[p], fontsize=9.5, fontweight='bold')
            if j == 0:
                ax.set_ylabel({**METRIC_LABELS, **COUNT_LABELS}[m], fontsize=10, fontweight='bold')
            for v, mu, d in zip(vals, means, data):
                rows.append({'metric': m, 'parameter': p, 'value': v, 'n': len(d), 'mean': mu,
                             'median': np.median(d) if len(d) else np.nan})
    handles = [
        plt.Line2D([], [], marker='o', ls='', color='#7F7F7F', alpha=0.6, markersize=4, label='Configuration'),
        plt.Line2D([], [], marker='o', ls='-', color='#203864', markersize=4, label='Mean per value'),
        plt.Line2D([], [], marker='*', ls='', color='#C00000', markeredgecolor='black', markersize=12,
                   label='Selected configuration (rank 1)')]
    if penal.any():
        handles.insert(1, plt.Line2D([], [], marker='x', ls='', color='#BFBFBF', markersize=5,
                                     label='Penalized (coverage < 0.6)'))
    if pub_differs:
        handles.append(plt.Line2D([], [], marker='D', ls='', color='#FFC000', markeredgecolor='black',
                                  markersize=6, label='Published configuration'))
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, -0.005))
    fig.suptitle(f'Grid search: {title} ({len(df)} configurations)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    pd.DataFrame(rows).round(4).to_csv(output_dir / (name.replace('fig_', '').replace('marginal_effects', 'marginal_means') + '.csv'), index=False)
    save(fig, output_dir, name, logger)
    return pub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', type=Path, required=True, help='grid_search_results_ranked.csv')
    ap.add_argument('--output-dir', type=Path, required=True)
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(a.output_dir / 'grid_search.log')
    df = pd.read_csv(a.input)
    # Row order of the figures published in the article: 5-metric average rank (u_mass included), with
    # the tie-breakers of the grid search. The selection itself is unchanged (4-metric average rank of
    # step 04); with both orders the selected configuration is rank 1, which is checked below. The row
    # order only matters for the reproducibility of the figures: it sets the jitter of the points of
    # Figure S3 (seeded random draws in row order) and the floating-point summation of the correlations.
    if 'avg_rank_5metrics' in df.columns:
        selected = df.iloc[0][PARAMS]
        df = df.sort_values(['avg_rank_5metrics', 'coverage_rank', 'silhouette_rank', 'coherence_c_npmi_rank',
                             'diversity_rank'], kind='stable').reset_index(drop=True)
        if not np.allclose(df.iloc[0][PARAMS].astype(float), selected.astype(float)):
            raise ValueError('the selected configuration is not rank 1 in the 5-metric order')
    metrics = [m for m in METRIC_LABELS if m in df.columns]
    logger.info(f'Input: {a.input} ({len(df)} configurations); metrics: {metrics}')
    create_summary_statistics(df, metrics, a.output_dir, logger)
    create_correlation_matrix(df, metrics, a.output_dir, logger)
    pub = create_marginal_effects(df, metrics, a.output_dir, logger)
    # selected vs published configuration
    best = df.iloc[0]
    out = []
    for lab, r in (('selected (rank 1)', best), ('published configuration', pub)):
        if r is None:
            continue
        d = {'configuration': lab, 'rank': int(df.index.get_loc(r.name)) + 1}
        d.update({p: r[p] for p in PARAMS})
        d.update({k: r[k] for k in metrics + ['n_topics', 'outliers', 'avg_rank', 'avg_rank_4metrics'] if k in r})
        out.append(d)
    if 'avg_rank_4metrics' in df.columns:
        r4 = df.sort_values(['avg_rank_4metrics', 'coverage_rank', 'silhouette_rank', 'coherence_c_npmi_rank',
                             'diversity_rank']).reset_index()
        for d in out:
            match = np.logical_and.reduce([np.isclose(r4[p], d[p]) for p in PARAMS])
            d['rank_4metrics'] = int(np.where(match)[0][0]) + 1
    pd.DataFrame(out).to_csv(a.output_dir / 'selected_vs_published.csv', index=False)
    logger.info('Selected vs published:\n' + pd.DataFrame(out).T.to_string())
    return 0


if __name__ == '__main__':
    sys.exit(main())
