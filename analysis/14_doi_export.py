#!/usr/bin/env python3
"""
Step 14: export the files deposited in the open-access dataset (DOI 10.48620/97138).

Why this step exists
--------------------
Section 6 of the manuscript ("Code, Data availability & Reproducibility") states that the harmonized
corpus, the analytical corpus, the topic modelling outputs of both pipeline phases and the final
dataset are deposited, and that raw abstract text is excluded from the deposited files in compliance
with the PubMed and Scopus copyright restrictions. This step builds exactly those files from the
pipeline outputs and removes every column that contains abstract text.

Every record keeps its bibliographic metadata (identifiers, DOI, PMID, Scopus EID, first author,
title, year, journal), which is sufficient to retrieve the original abstract from the source database.

Exported files (<output-dir>)
-----------------------------
  00_03_harmonized_corpus.csv        harmonized corpus after quality control (44,826 records)
  11_phase2A_document_topics.csv     analytical corpus with its Phase 2A topic (12,077 documents)
  11_phase2A_topic_info_llm.csv      Phase 2A topics (175 + outliers) with the LLM labels of step 06
  11_phase2B_topic_info_llm.csv      Phase 2B topics (128 + outliers) with the LLM labels of step 10
  13_final_dataset.csv               final dataset (5,309 documents in 110 Phase 2B topics)
The deposit also contains README_DATA.md (written by hand, not by this step).
step_14_summary.json (rows, columns, removed columns, md5 of every file) and the log are run records,
not deposited.

Inputs: <output-base>/00_03_harmonization_qc, 11_apply_qc, 13_final_dataset
"""

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import pandas as pd

# Columns that contain abstract text (copyright-restricted): never exported.
#   Abstract              harmonized abstract (00_03)
#   Document              abstract text used by BERTopic (document_info files)
#   Representative_Docs   abstracts of the representative documents (topic and document files);
#                         the topic files keep their identifiers in Representative_Docs_doc_ids
TEXT_COLUMNS = ['Abstract', 'Document', 'Representative_Docs']

# Long free-text columns that are allowed in the export: model keywords and LLM-generated fields
# (no abstract text). Any other string column with long values stops the export.
ALLOWED_LONG_TEXT = {'Representation', 'Top_n_words', 'TopWordsUsed', 'Name', 'Title', 'meta_Title',
                     'pubmed_authors_full', 'Representative_Docs_doc_ids'}
LONG_TEXT_CHARS = 150   # median length above which a string column is considered free text

EXPORTS = [
    # (output name, input relative to output-base, expected number of rows)
    ('00_03_harmonized_corpus.csv', '00_03_harmonization_qc/merged_harmonized.csv', 44826),
    ('11_phase2A_document_topics.csv', '11_apply_qc/05_bertopic_full/document_info_full.csv', 12077),
    ('11_phase2A_topic_info_llm.csv', '11_apply_qc/06_llm_labels/topic_info_with_llm.csv', 176),
    ('11_phase2B_topic_info_llm.csv', '11_apply_qc/10_label_topics/topic_info_with_llm_rerun.csv', 129),
    ('13_final_dataset.csv', '13_final_dataset/final_dataset.csv', 5309),
]


def configure_logging(log_file: Path) -> logging.Logger:
    logger = logging.getLogger('step14')
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, mode='w')):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def check_no_free_text(df: pd.DataFrame, name: str):
    """Stop if a string column outside the allowed list holds long free text (possible abstract)."""
    for col in df.columns:
        if col in ALLOWED_LONG_TEXT or col.startswith('LLM_') or df[col].dtype != object:
            continue
        lengths = df[col].dropna().astype(str).str.len()
        if len(lengths) and lengths.median() > LONG_TEXT_CHARS:
            raise ValueError(f'{name}: column {col!r} looks like free text (median {lengths.median():.0f} chars); '
                             'add it to TEXT_COLUMNS or to ALLOWED_LONG_TEXT after checking it')


def main():
    ap = argparse.ArgumentParser(description='Step 14: files for the DOI deposit, without abstract text')
    ap.add_argument('--output-base', type=Path, required=True, help='pipeline output root (generated_data/)')
    ap.add_argument('--output-dir', type=Path, required=True)
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(a.output_dir / 'step_14_doi_export.log')
    logger.info(f'Output base: {a.output_base}')
    logger.info(f'Output dir:  {a.output_dir}')

    files = []
    for out_name, rel, n_expected in EXPORTS:
        src = a.output_base / rel
        df = pd.read_csv(src, low_memory=False)
        dropped = [c for c in TEXT_COLUMNS if c in df.columns]
        df = df.drop(columns=dropped)
        if len(df) != n_expected:
            raise ValueError(f'{out_name}: {len(df)} rows, expected {n_expected}')
        check_no_free_text(df, out_name)
        dst = a.output_dir / out_name
        df.to_csv(dst, index=False)
        files.append({'file': out_name, 'source': rel, 'rows': len(df), 'columns': df.shape[1],
                         'dropped_columns': ';'.join(dropped), 'md5': md5sum(dst)})
        logger.info(f'{out_name:36s} {len(df):>7,} rows  {df.shape[1]:>3} columns  dropped: {dropped or "-"}')

    # Consistency between files: final dataset ⊂ Phase 2B documents after QC (not deposited)
    # ⊂ Phase 2A documents (analytical corpus) ⊂ harmonized corpus; final topics ⊂ Phase 2B topics
    def doc_ids(path):
        return set(pd.read_csv(path, usecols=['doc_id'])['doc_id'])
    final = doc_ids(a.output_dir / '13_final_dataset.csv')
    phase2b = doc_ids(a.output_base / '11_apply_qc/09_train_rerun/document_info_rerun.csv')
    phase2a = doc_ids(a.output_dir / '11_phase2A_document_topics.csv')
    corpus = doc_ids(a.output_dir / '00_03_harmonized_corpus.csv')
    assert final <= phase2b <= phase2a <= corpus, 'doc_id subsets broken'
    final_topics = set(pd.read_csv(a.output_dir / '13_final_dataset.csv', usecols=['Topic'])['Topic'])
    phase2b_topics = set(pd.read_csv(a.output_dir / '11_phase2B_topic_info_llm.csv', usecols=['Topic'])['Topic'])
    assert final_topics <= phase2b_topics - {-1}, 'final topics missing from the Phase 2B topic file'
    logger.info('doc_id check: final dataset ⊂ Phase 2B ⊂ Phase 2A ⊂ harmonized corpus; '
                f'{len(final_topics)} final topics ⊂ Phase 2B topics')

    with open(a.output_dir / 'step_14_summary.json', 'w') as f:
        json.dump({'files': files, 'text_columns_removed': TEXT_COLUMNS}, f, indent=2)
    logger.info(f'Summary: {a.output_dir / "step_14_summary.json"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
