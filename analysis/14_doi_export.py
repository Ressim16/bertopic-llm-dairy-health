#!/usr/bin/env python3
"""
Step 14: export the files deposited in the open-access dataset (DOI 10.48620/97138).

Why this step exists
--------------------
Section 6 of the manuscript ("Code, Data availability & Reproducibility") states that the harmonized
corpus, the analytical corpus, the topic modelling outputs of both pipeline phases and the final
dataset are deposited, and that raw abstract text is excluded from the deposited files in compliance
with the PubMed and Scopus copyright restrictions. This step builds exactly those files from the
pipeline outputs, removes every column that contains abstract text, and writes a manifest (rows,
columns, md5) so that the deposit can be checked against the pipeline at any time.

Every record keeps its bibliographic metadata (identifiers, DOI, PMID, Scopus EID, first author,
title, year, journal), which is sufficient to retrieve the original abstract from the source database.

Exported files (<output-dir>)
-----------------------------
  00_03_harmonized_corpus.csv        harmonized corpus after quality control (44,826 records)
  11_phase2A_document_topics.csv     analytical corpus with its Phase 2A topic (12,077 documents)
  11_phase2A_topic_info_llm.csv      Phase 2A topics (175 + outliers) with the LLM labels of step 06
  11_phase2B_document_topics.csv     curated corpus with its Phase 2B topic (9,180 documents)
  11_phase2B_topic_info_llm.csv      Phase 2B topics (128 + outliers) with the LLM labels of step 10
  11_qc_removed_documents.csv        fitted documents removed by the quality control, with the reason
  12_evaluation_metrics.csv          model metrics as fitted and after quality control
  13_final_dataset.csv               final dataset (5,309 documents, 110 topics)
  13_final_topics.csv                the 110 topics of the final dataset with their LLM labels
  13_removed_from_final.csv          Phase 2B documents not in the final dataset, with the reason
  MANIFEST_md5.csv                   file, rows, columns, md5 of every exported file

Inputs: <output-base>/00_03_harmonization_qc, 11_apply_qc, 12_evaluate_runs, 13_final_dataset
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

# Columns of the evaluation table that only describe local paths of the run
PATH_COLUMNS = ['model_dir', 'input_csv', 'umap_path']

# Long free-text columns that are allowed in the export: model keywords and LLM-generated fields
# (no abstract text). Any other string column with long values stops the export.
ALLOWED_LONG_TEXT = {'Representation', 'Top_n_words', 'TopWordsUsed', 'Name', 'Title', 'meta_Title',
                     'pubmed_authors_full', 'Representative_Docs_doc_ids', 'reason', 'qc_reason'}
LONG_TEXT_CHARS = 150   # median length above which a string column is considered free text

EXPORTS = [
    # (output name, input relative to output-base, expected number of rows or None)
    ('00_03_harmonized_corpus.csv', '00_03_harmonization_qc/merged_harmonized.csv', 44826),
    ('11_phase2A_document_topics.csv', '11_apply_qc/05_bertopic_full/document_info_full.csv', 12077),
    ('11_phase2A_topic_info_llm.csv', '11_apply_qc/06_llm_labels/topic_info_with_llm.csv', 176),
    ('11_phase2B_document_topics.csv', '11_apply_qc/09_train_rerun/document_info_rerun.csv', 9180),
    ('11_phase2B_topic_info_llm.csv', '11_apply_qc/10_label_topics/topic_info_with_llm_rerun.csv', 129),
    ('11_qc_removed_documents.csv', '11_apply_qc/removed_documents.csv', None),
    ('12_evaluation_metrics.csv', '12_evaluate_runs/evaluation_results.csv', 4),
    ('13_final_dataset.csv', '13_final_dataset/final_dataset.csv', 5309),
    ('13_final_topics.csv', '13_final_dataset/final_topics.csv', 110),
    ('13_removed_from_final.csv', '13_final_dataset/removed_from_final.csv', None),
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

    manifest = []
    for out_name, rel, n_expected in EXPORTS:
        src = a.output_base / rel
        df = pd.read_csv(src, low_memory=False)
        dropped = [c for c in TEXT_COLUMNS + PATH_COLUMNS if c in df.columns]
        df = df.drop(columns=dropped)
        if n_expected is not None and len(df) != n_expected:
            raise ValueError(f'{out_name}: {len(df)} rows, expected {n_expected}')
        check_no_free_text(df, out_name)
        dst = a.output_dir / out_name
        df.to_csv(dst, index=False)
        manifest.append({'file': out_name, 'source': rel, 'rows': len(df), 'columns': df.shape[1],
                         'dropped_columns': ';'.join(dropped), 'md5': md5sum(dst)})
        logger.info(f'{out_name:36s} {len(df):>7,} rows  {df.shape[1]:>3} columns  dropped: {dropped or "-"}')

    # Consistency between files: the final dataset is a subset of Phase 2B, itself a subset of Phase 2A
    ids = {m['file']: set(pd.read_csv(a.output_dir / m['file'], usecols=['doc_id'])['doc_id'])
           for m in manifest if m['file'] in ('00_03_harmonized_corpus.csv', '11_phase2A_document_topics.csv',
                                              '11_phase2B_document_topics.csv', '13_final_dataset.csv')}
    assert ids['13_final_dataset.csv'] <= ids['11_phase2B_document_topics.csv'] \
        <= ids['11_phase2A_document_topics.csv'] <= ids['00_03_harmonized_corpus.csv'], 'doc_id subsets broken'
    logger.info('doc_id check: final dataset ⊂ Phase 2B ⊂ Phase 2A ⊂ harmonized corpus')

    pd.DataFrame(manifest).to_csv(a.output_dir / 'MANIFEST_md5.csv', index=False)
    with open(a.output_dir / 'step_14_summary.json', 'w') as f:
        json.dump({'files': manifest, 'text_columns_removed': TEXT_COLUMNS}, f, indent=2)
    logger.info(f'Manifest: {a.output_dir / "MANIFEST_md5.csv"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
