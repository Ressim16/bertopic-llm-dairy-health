"""Data tests: frozen inputs, final dataset and DOI export.

They need the local data/ and generated_data/ folders (not versioned) and are skipped otherwise.
Expected values are those reported in the manuscript.
"""
import hashlib
import json

import pandas as pd
import pytest

from conftest import require

REMOVED_TOPICS = {0, 19, 23, 31, 38, 43, 48, 53, 58, 74, 77, 81, 99, 106, 108, 112, 119, 123}


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- frozen inputs
def test_frozen_00_02_output(frozen_dir):
    """The frozen 00_02 output is the published run (md5 recorded when it was frozen)."""
    listing = require(frozen_dir / '00_02_threshold' / 'FROZEN_FROM_PUBLISHED_md5.txt')
    for line in listing.read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        digest, name = line.split()
        assert md5(frozen_dir / '00_02_threshold' / name) == digest, name


@pytest.mark.parametrize('name, digest', [
    ('06_llm_labels_published.csv', '1e355e70a96b4b0dc540028e8d39809a'),
    ('10_llm_labels_published.csv', '88d56ea58536461bf63bf9ceb4ec6811'),
])
def test_frozen_llm_labels(frozen_dir, name, digest):
    assert md5(require(frozen_dir / name)) == digest


def test_topics_to_remove(frozen_dir):
    """Step-13 input: the 18 off-domain topics of the expert review (Supplementary Methods S5)."""
    df = pd.read_csv(require(frozen_dir / '13_topics_to_remove.csv'))
    assert list(df.columns) == ['Topic', 'reason']
    assert set(df['Topic']) == REMOVED_TOPICS and df['Topic'].is_unique
    assert df['reason'].notna().all() and (df['reason'].str.strip() != '').all()


def test_frozen_00_02_size(frozen_dir):
    path = require(frozen_dir / '00_02_threshold' / 'merged_cleaned_auto_dedup_af_2000.csv')
    assert len(pd.read_csv(path, usecols=[0])) == 47327


# ---------------------------------------------------------------- final dataset (step 13)
def test_final_dataset(generated_data):
    d = generated_data / '13_final_dataset'
    final = pd.read_csv(require(d / 'final_dataset.csv'), usecols=['doc_id', 'Topic'])
    topics = pd.read_csv(d / 'final_topics.csv', usecols=['Topic', 'Count'])
    summary = json.loads((d / 'final_dataset_summary.json').read_text())
    assert len(final) == 5309 and final['doc_id'].is_unique
    assert final['Topic'].nunique() == 110 and len(topics) == 110
    assert -1 not in set(final['Topic'])
    assert not REMOVED_TOPICS & set(final['Topic'])
    assert final['Topic'].value_counts().sort_index().tolist() == topics.set_index('Topic')['Count'].sort_index().tolist()
    assert (summary['documents_after_qc'], summary['outliers_removed'], summary['documents_in_removed_topics'],
            summary['final_documents'], summary['final_topics']) == (9180, 2093, 1778, 5309, 110)


def test_phase_counts_after_qc(generated_data):
    qc = generated_data / '11_apply_qc'
    a = pd.read_csv(require(qc / '05_bertopic_full' / 'document_info_full.csv'), usecols=['Topic'])
    b = pd.read_csv(qc / '09_train_rerun' / 'document_info_rerun.csv', usecols=['Topic'])
    assert (len(a), (a['Topic'] == -1).sum(), a.loc[a['Topic'] != -1, 'Topic'].nunique()) == (12077, 3481, 175)
    assert (len(b), (b['Topic'] == -1).sum(), b.loc[b['Topic'] != -1, 'Topic'].nunique()) == (9180, 2093, 128)


# ---------------------------------------------------------------- DOI export (step 14)
def test_doi_export(generated_data):
    """The deposited files: expected set, rows, md5 recorded by step 14, no abstract text."""
    d = generated_data / '14_doi_export'
    summary = json.loads(require(d / 'step_14_summary.json').read_text())
    expected_rows = {'00_03_harmonized_corpus.csv': 44826, '11_phase2A_document_topics.csv': 12077,
                     '11_phase2A_topic_info_llm.csv': 176, '11_phase2B_topic_info_llm.csv': 129,
                     '13_final_dataset.csv': 5309}
    assert {f['file'] for f in summary['files']} == set(expected_rows)
    assert sorted(p.name for p in d.glob('*.csv')) == sorted(expected_rows), 'unexpected csv in the deposit folder'
    for f in summary['files']:
        path = d / f['file']
        assert md5(path) == f['md5'], f['file']
        assert f['rows'] == expected_rows[f['file']], f['file']
        cols = pd.read_csv(path, nrows=0).columns
        assert not {'Abstract', 'Document', 'Representative_Docs'} & set(cols), f['file']
