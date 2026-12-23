#!/usr/bin/env python3
"""
Step 13: final dataset.

Starts from the Phase 2B documents after quality control (11_apply_qc/09_train_rerun/document_info_rerun.csv)
and removes:
  - the outliers (Topic -1): documents that HDBSCAN did not assign to any topic (model decision);
  - the topics listed in resources/13_topics_to_remove.csv (columns: Topic, reason). The list was decided
    by the authors after expert review of every Phase 2B topic (off-domain topics); an empty list removes
    the outliers only.

Outputs (<output-dir>):
  final_dataset.csv          one row per document: doc_id, Topic, LLM topic label, harmonized metadata and text
  final_topics.csv           topics kept, with document counts and LLM labels
  removed_from_final.csv     documents removed at this step, with the reason (outlier / topic id + reason)
  final_dataset_summary.json counts
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description='Step 13: final dataset (remove outliers and manually selected topics)')
    ap.add_argument('--qc-dir', type=Path, required=True, help='output of step 11_apply_qc')
    ap.add_argument('--topics-to-remove', type=Path, required=True, help='CSV with columns Topic, reason')
    ap.add_argument('--output-dir', type=Path, required=True)
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(a.output_dir / 'step_13_final_dataset.log', mode='w')])
    log = logging.getLogger('step13')

    docs = pd.read_csv(a.qc_dir / '09_train_rerun' / 'document_info_rerun.csv')
    topics = pd.read_csv(a.qc_dir / '10_label_topics' / 'topic_info_with_llm_rerun.csv')
    rm = pd.read_csv(a.topics_to_remove)
    if not {'Topic', 'reason'} <= set(rm.columns):
        raise ValueError(f'{a.topics_to_remove} must have the columns Topic, reason')
    rm['Topic'] = rm['Topic'].astype(int)
    unknown = set(rm['Topic']) - set(topics['Topic'])
    if unknown or -1 in set(rm['Topic']):
        raise ValueError(f'unknown topic ids in {a.topics_to_remove}: {sorted(unknown | ({-1} & set(rm.Topic)))}')
    if rm['reason'].isna().any() or (rm['reason'].astype(str).str.strip() == '').any():
        raise ValueError('every removed topic needs a reason')
    reason = dict(zip(rm['Topic'], rm['reason']))
    log.info(f'Phase 2B documents after QC: {len(docs):,}; manually removed topics: {len(reason)}')

    drop_out = docs['Topic'] == -1
    drop_top = docs['Topic'].isin(reason)
    removed = docs.loc[drop_out | drop_top, ['doc_id', 'Topic', 'meta_Title']].copy()
    removed['reason'] = removed['Topic'].map(
        lambda t: 'outlier (Topic -1): not assigned to any topic by HDBSCAN (model decision)' if t == -1
        else f'topic removed after expert review: {reason[t]}')
    removed.to_csv(a.output_dir / 'removed_from_final.csv', index=False)

    label = topics.set_index('Topic')['LLM_RefinedTitle']
    final = docs[~(drop_out | drop_top)].copy()
    final.insert(2, 'LLM_RefinedTitle', final['Topic'].map(label))
    final.to_csv(a.output_dir / 'final_dataset.csv', index=False)
    kept = topics[(topics['Topic'] != -1) & ~topics['Topic'].isin(reason)]
    kept.drop(columns=[c for c in ('Representative_Docs',) if c in kept.columns]).to_csv(a.output_dir / 'final_topics.csv', index=False)

    # one entry per removed topic: LLM label, number of documents after QC, reason (Supplementary table)
    n_docs = docs['Topic'].value_counts()
    removed_topics = [{'Topic': int(k), 'LLM_RefinedTitle': str(label.get(k, '')),
                       'n_documents': int(n_docs.get(k, 0)), 'reason': v} for k, v in reason.items()]
    summary = {'documents_after_qc': int(len(docs)), 'outliers_removed': int(drop_out.sum()),
               'topics_removed': removed_topics,
               'documents_in_removed_topics': int(drop_top.sum()),
               'final_documents': int(len(final)), 'final_topics': int(len(kept))}
    json.dump(summary, open(a.output_dir / 'final_dataset_summary.json', 'w'), indent=2)
    log.info(f"Outliers removed: {summary['outliers_removed']:,}; documents in removed topics: "
             f"{summary['documents_in_removed_topics']:,}")
    log.info(f"FINAL DATASET: {summary['final_documents']:,} documents in {summary['final_topics']} topics")
    return 0


if __name__ == '__main__':
    sys.exit(main())
