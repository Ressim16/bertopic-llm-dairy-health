#!/usr/bin/env python3
"""
Supplementary Figure S1: precision, recall and F-beta (beta = 0.5) of the similarity threshold used for
the pairwise (near-duplicate) deduplication, step 00_02.

Input : threshold_metrics.csv and threshold_statistics.json of step 00_02
        (published run, frozen in data/frozen/00_02_threshold/)
Output: <output-dir>/fig_00_02_threshold_metrics.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

# validated categorical slots 1-3 (light surface); secondary encoding = line style + direct labels
C_P, C_R, C_F = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e6e5e0'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metrics', type=Path, required=True)
    ap.add_argument('--stats', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(a.metrics)
    st = json.load(open(a.stats))
    beta = st['beta']
    fcol = f'f{beta:g}'
    tau = st['auto_threshold']
    sel = m.iloc[(m['threshold'] - tau).abs().argmin()]

    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                         'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.grid(axis='y', color=GRID, lw=0.8, zorder=0)
    ax.hlines(st['target_precision'], m['threshold'].min(), m['threshold'].max(), color=INK2, lw=0.9,
              ls=(0, (1, 2)), zorder=1)
    ax.text(0.79, st['target_precision'] + 0.012, f"target precision = {st['target_precision']:.2f}",
            color=INK2, fontsize=8, va='bottom')
    ax.axvline(tau, color=INK2, lw=1.0, ls='--', zorder=1)
    for col, c, ls, lab in (('precision', C_P, '-', 'Precision'), ('recall', C_R, (0, (5, 2)), 'Recall'),
                            (fcol, C_F, (0, (1, 1.5)), f'F$_{{{beta:g}}}$')):
        ax.plot(m['threshold'], m[col], color=c, lw=2, ls=ls, label=lab, zorder=3, solid_capstyle='round')
        dy = 0.03 if col == 'precision' else 0.0   # keep the label clear of the target-precision line
        ax.text(m['threshold'].iloc[-1] + 0.004, m[col].iloc[-1] + dy, lab, color=INK, fontsize=8.5, va='center')
        ax.plot(tau, sel[col], 'o', ms=8, mfc=c, mec='white', mew=2, zorder=4)
    ax.annotate(f"Selected threshold τ* = {tau:.3f}\n"
                f"precision = {sel['precision']:.3f}\nrecall = {sel['recall']:.3f}\n"
                f"F$_{{{beta:g}}}$ = {sel[fcol]:.3f}\n"
                f"TP = {int(sel['tp'])}, FP = {int(sel['fp'])}, FN = {int(sel['fn'])}, TN = {int(sel['tn'])}",
                xy=(tau, sel['recall']), xytext=(0.775, 0.20), fontsize=8, color=INK,
                bbox=dict(boxstyle='round,pad=0.4', fc='white', ec=GRID),
                arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
    ax.set_xlim(0.695, 1.03)
    ax.set_ylim(0, 1.08)
    ax.set_xticks([0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    ax.set_xlabel('TF-IDF cosine similarity threshold τ')
    ax.set_ylabel('Score')
    ax.legend(loc='lower left', frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(a.output_dir / 'fig_00_02_threshold_metrics.png', dpi=300, bbox_inches='tight')
    print(sel.to_dict())


if __name__ == '__main__':
    main()
