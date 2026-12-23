#!/usr/bin/env python3
"""
Step 11: apply the harmonization and quality control (step 00_03) to the
topic models of steps 05 and 09.

Why this step exists
--------------------
Steps 01-10 reproduce the published models, which were fitted on the 00_02 corpus. Step 00_03
(harmonization and quality control) identifies records that must not be part of the analysed corpus:
cross-source duplicates, non-articles (books, NCBI Bookshelf), errata/retractions, abstracts outside
30-1,000 words, non-English and empty records. It also normalizes the text. Refitting the models on
the harmonized corpus would produce different topics (seed-level variability, ARI ~0.2-0.4) and would
invalidate the manual curation of step 07, which is defined on the topic ids of the step-05 model.
The topic models are therefore kept as fitted, and the quality control is applied to their outputs:

  - every fitted document is linked to its 00_03 record (doc_id) through the 00_02 row;
  - documents removed by 00_03 are dropped;
  - documents that no longer pass the 01_filter criteria once their text is harmonized are dropped
    (risk marker present only in source-specific artefacts, e.g. a publisher copyright line such as
    "(c) American Dairy Science Association");
  - documents that pass 01_filter only after harmonization are NOT added (they were not part of the
    fitted corpus); they are listed in newly_passing_not_included.csv;
  - topic ids, names, keywords and LLM labels are those of the fitted models; topic sizes are recounted.

Outputs (<output-dir>, same file names as the fitted outputs, plus doc_id and QC columns):
  05_bertopic_full/document_info_full.csv, topic_info_full.csv
  06_llm_labels/topic_info_with_llm.csv, topic_labels_llm.csv
  07_filtered/abstracts_topic_filtered.csv
  09_train_rerun/document_info_rerun.csv, topic_info_rerun.csv
  10_label_topics/topic_info_with_llm_rerun.csv, topic_labels_llm_rerun.csv
  removed_documents.csv            every fitted document dropped, with the reason
  newly_passing_not_included.csv   documents passing 01_filter only after harmonization
  qc_summary.json                  counts used in the manuscript (filter statistics, token counts, ...)
Added columns: doc_id, row_fitted (row in the fitted corpus), harmonized metadata (meta_*);
topic files: Count_fitted, Count_diff, Representative_Docs_doc_ids, Representative_Docs_n_removed,
LLM_input_docs_n_removed. Document = harmonized abstract.
"""

import argparse
import ast
import importlib.util
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

META = ['source', 'sources_all', 'PMID', 'DOI', 'first_author', 'Title', 'Year', 'Journal',
        'scopus_eid', 'scopus_doc_type']
KEY = ['Title', 'Abstract']


def configure_logging(log_file):
    logger = logging.getLogger('step11')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, mode='w')):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def l2(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def llm_input_docs(emb, topics, k=10):
    """Top-k documents closest to the topic centroid (cosine): the documents sent to the LLM in steps 06/10."""
    e = l2(emb)
    out = {}
    for t in sorted(set(topics)):
        if t == -1:
            continue
        idx = np.where(topics == t)[0]
        c = e[idx].mean(0, keepdims=True)
        c = c / max(np.linalg.norm(c), 1e-12)
        out[t] = idx[np.argsort(-(e[idx] @ c.T).ravel())[:k]]
    return out


def link_rows(df, src, what, log):
    """Link rows of a fitted-corpus file to the 00_02 rows (exact Title + Abstract match)."""
    m = df[KEY].reset_index().rename(columns={'index': 'row_fitted'}).merge(src[KEY + ['row_00_02']], on=KEY, how='left')
    if m['row_00_02'].isna().any() or len(m) != len(df):
        raise ValueError(f'{what}: {int(m.row_00_02.isna().sum())} rows not found verbatim in the 00_02 file')
    log.info(f'  {what}: {len(m):,} rows linked to the 00_02 file')
    return m.sort_values('row_fitted').reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description='Step 11: apply harmonization and QC (00_03) to the fitted topic models')
    ap.add_argument('--output-base', type=Path, required=True, help='pipeline output root (generated_data/)')
    ap.add_argument('--script-dir', type=Path, required=True, help='directory containing 01_filter.py')
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--frozen-00-02-dir', type=Path, default=None,
                    help='step 00_02 output read by the fitted models (default: <output-base>/00_02_threshold; '
                         'the pipeline passes the frozen published run, data/frozen/00_02_threshold)')
    ap.add_argument('--model-name', default='pritamdeka/S-BioBert-snli-multinli-stsb',
                    help='tokenizer used to count abstracts longer than 512 tokens')
    ap.add_argument('--max-tokens', type=int, default=512)
    ap.add_argument('--top-k-llm-docs', type=int, default=10)
    a = ap.parse_args()
    B, O = a.output_base, a.output_dir
    D02 = a.frozen_00_02_dir or (B / '00_02_threshold')
    O.mkdir(parents=True, exist_ok=True)
    for sub in ('05_bertopic_full', '06_llm_labels', '07_filtered', '09_train_rerun', '10_label_topics'):
        (O / sub).mkdir(exist_ok=True)
    log = configure_logging(O / 'step_11_apply_qc.log')
    log.info('=' * 70)
    log.info('STEP 11: APPLY HARMONIZATION AND QUALITY CONTROL (00_03) TO THE FITTED MODELS')
    log.info('=' * 70)

    # ------------------------------------------------------------ inputs
    src = pd.read_csv(D02 / 'merged_cleaned_auto_dedup_af_2000.csv', usecols=KEY)
    src['row_00_02'] = np.arange(len(src))
    if src.duplicated(KEY).any():
        raise ValueError('00_02 file: Title + Abstract is not a unique key')
    cw = pd.read_csv(B / '00_03_harmonization_qc/crosswalk_00_02_row_to_doc_id.csv')
    harm = pd.read_csv(B / '00_03_harmonization_qc/merged_harmonized.csv')
    f01mod = load_module(a.script_dir / '01_filter.py', 'filter01')
    log.info(f'  00_02 corpus: {len(src):,} records; harmonized corpus (00_03): {len(harm):,} records')

    # ------------------------------------------------------------ 01_filter on the harmonized text
    risk_h = harm['Abstract'].apply(f01mod.has_risk_marker)
    excl_h = harm['Abstract'].apply(f01mod.contains_excluded_term)
    pass_h = set(harm.loc[risk_h & ~excl_h, 'doc_id'])
    log.info(f'  01_filter criteria on the harmonized corpus: risk marker {int(risk_h.sum()):,} '
             f'({100 * risk_h.mean():.1f}%), exclusion terms {int(excl_h.sum()):,} ({100 * excl_h.mean():.1f}%), '
             f'both criteria met {len(pass_h):,}')

    # ------------------------------------------------------------ phase 2A corpus (01 = 02 rows = 05 rows)
    f01 = pd.read_csv(B / '01_filter/filtered_abstracts.csv')
    A = link_rows(f01, src, '01_filter corpus (fitted, phase 2A)', log).merge(cw, on='row_00_02', how='left')
    if A['doc_id'].isna().any():
        raise ValueError('some fitted documents have no doc_id in the 00_03 crosswalk')
    orig = f01['Abstract'].fillna('').astype(str)
    A['risk_original'] = orig.apply(f01mod.has_risk_marker).values
    harm_text = harm.set_index('doc_id')['Abstract']
    A['risk_harmonized'] = A['doc_id'].map(lambda d: f01mod.has_risk_marker(harm_text[d]) if d in harm_text.index else False)
    A['excl_harmonized'] = A['doc_id'].map(lambda d: f01mod.contains_excluded_term(harm_text[d]) if d in harm_text.index else False)

    def reason(r):
        if r.status != 'kept':
            return f'00_03:{r.removal_reason}'
        if r.doc_id in pass_h:
            return ''
        if r.excl_harmonized:
            return '01_filter:exclusion_term_after_harmonization'
        if r.risk_original and not r.risk_harmonized:
            return '01_filter:risk_marker_absent_from_harmonized_text'
        return '01_filter:other'
    A['qc_reason'] = A.apply(reason, axis=1)
    keepA = (A['qc_reason'] == '').values
    log.info(f'  Phase 2A corpus: fitted {len(A):,} -> after QC {keepA.sum():,}')
    for k, v in A.loc[~keepA, 'qc_reason'].value_counts().items():
        log.info(f'    removed  {k:55s} {v:>5,}')

    newly = harm[harm['doc_id'].isin(pass_h - set(A['doc_id']))]
    newly[['doc_id', 'source', 'DOI', 'PMID', 'Year', 'Title']].to_csv(O / 'newly_passing_not_included.csv', index=False)
    log.info(f'  Documents passing 01_filter only after harmonization (not added): {len(newly):,}')

    # ------------------------------------------------------------ phase 2B corpus (07 = 08 rows = 09 rows)
    f07 = pd.read_csv(B / '07_filtered/abstracts_topic_filtered.csv')
    Bm = link_rows(f07, src, '07_filtered corpus (fitted, phase 2B)', log)
    Bm = Bm.merge(A[['row_00_02', 'doc_id', 'qc_reason']], on='row_00_02', how='left')
    if Bm['doc_id'].isna().any():
        raise ValueError('some 07 documents are not part of the 01 corpus')
    keepB = (Bm['qc_reason'] == '').values
    log.info(f'  Phase 2B corpus: fitted {len(Bm):,} -> after QC {keepB.sum():,}')

    di05 = pd.read_csv(B / '05_bertopic_full/document_info_full.csv')
    di09 = pd.read_csv(B / '09_train_rerun/document_info_rerun.csv')
    if len(di05) != len(A) or not (di05['Document'].fillna('').values == orig.values).all():
        raise ValueError('05 document_info is not aligned with the 01_filter rows')
    if len(di09) != len(Bm) or not (di09['Document'].fillna('').values == f07['Abstract'].fillna('').values).all():
        raise ValueError('09 document_info is not aligned with the 07 rows')
    removed07 = set(json.load(open(B / '07_filtered/step_07_summary.json'))['topic_classification']['removed_topic_ids'])
    kept07 = ~di05['Topic'].isin(removed07).values
    if kept07.sum() != len(Bm):
        raise ValueError('07 corpus size differs from the documents of the kept 05 topics')

    # ------------------------------------------------------------ removed documents
    rem = A.loc[~keepA, ['doc_id', 'row_fitted', 'qc_reason', 'kept_doc_id', 'source']].copy()
    rem['topic_05'] = di05['Topic'].values[~keepA]
    rem['in_curated_corpus_07'] = kept07[~keepA]
    t09 = dict(zip(Bm['doc_id'], di09['Topic']))
    rem['topic_09'] = rem['doc_id'].map(t09).astype('Int64')
    rem = rem.merge(harm[['doc_id', 'DOI', 'Year', 'Title']], on='doc_id', how='left')
    rem['Title'] = rem['Title'].fillna(pd.Series(f01['Title'].values[~keepA], index=rem.index))
    rem.to_csv(O / 'removed_documents.csv', index=False)

    # ------------------------------------------------------------ per-phase outputs
    def build_phase(tag, doc_info, ids, keep, topic_info, labels_llm, info_llm, emb, out_dirs, names):
        di = doc_info.copy()
        di.insert(0, 'row_fitted', np.arange(len(di)))
        di.insert(0, 'doc_id', ids)
        keep_ids = set(np.asarray(ids)[keep])
        text_to_id = dict(zip(doc_info['Document'], ids))
        rep_ids, rep_txt, rep_rm = {}, {}, {}
        for _, r in topic_info.iterrows():
            docs = ast.literal_eval(r['Representative_Docs']) if isinstance(r['Representative_Docs'], str) else []
            idl = [text_to_id.get(d, 'NOT_FOUND') for d in docs]
            rep_ids[r.Topic], rep_rm[r.Topic] = idl, sum(i not in keep_ids for i in idl)
            rep_txt[r.Topic] = str([harm_text[i] for i in idl if i in keep_ids])
        top = llm_input_docs(emb, doc_info['Topic'].values, a.top_k_llm_docs)
        llm_rm = {t: int(sum(ids[i] not in keep_ids for i in idx)) for t, idx in top.items()}
        log.info(f'  [{tag}] topics whose LLM input documents include removed records: '
                 f'{sum(v > 0 for v in llm_rm.values())} / {len(llm_rm)} (total {sum(llm_rm.values())}, '
                 f'max {max(llm_rm.values())} per topic)')
        dk = di[keep].copy()
        dk['Document'] = dk['doc_id'].map(harm_text).values
        dk['Representative_Docs'] = dk['Topic'].map(rep_txt)
        dk = dk.merge(harm[['doc_id'] + META].rename(columns={c: f'meta_{c}' for c in META}), on='doc_id', how='left')
        dk.to_csv(out_dirs[0] / names[0], index=False)
        cnt = dk['Topic'].value_counts()
        ti = topic_info.copy()
        ti['Count_fitted'] = ti['Count']
        ti['Count'] = ti['Topic'].map(cnt).fillna(0).astype(int)
        ti['Count_diff'] = ti['Count'] - ti['Count_fitted']
        ti['Representative_Docs'] = ti['Topic'].map(rep_txt)
        ti['Representative_Docs_doc_ids'] = ti['Topic'].map(lambda t: str(rep_ids.get(t, [])))
        ti['Representative_Docs_n_removed'] = ti['Topic'].map(rep_rm).fillna(0).astype(int)
        ti['LLM_input_docs_n_removed'] = ti['Topic'].map(llm_rm).astype('Int64')
        ti.to_csv(out_dirs[0] / names[1], index=False)
        llm_cols = [c for c in info_llm.columns if c not in topic_info.columns and c != 'LLM_Confidence']
        ti.merge(info_llm[['Topic'] + llm_cols], on='Topic', how='left').to_csv(out_dirs[1] / names[2], index=False)
        lb = labels_llm.drop(columns=[c for c in labels_llm.columns if c == 'LLM_Confidence'])
        lb.merge(ti[['Topic', 'Count', 'Count_fitted', 'Count_diff', 'LLM_input_docs_n_removed']], on='Topic',
                 how='left').to_csv(out_dirs[1] / names[3], index=False)
        return dk, ti

    dkA, tiA = build_phase(
        '2A', di05, A['doc_id'].values, keepA, pd.read_csv(B / '05_bertopic_full/topic_info_full.csv'),
        pd.read_csv(B / '06_llm_labels/topic_labels_llm.csv'), pd.read_csv(B / '06_llm_labels/topic_info_with_llm.csv'),
        np.load(B / '03_embeddings/embeddings.npy'), [O / '05_bertopic_full', O / '06_llm_labels'],
        ['document_info_full.csv', 'topic_info_full.csv', 'topic_info_with_llm.csv', 'topic_labels_llm.csv'])
    f07k = harm.set_index('doc_id').loc[Bm.loc[keepB, 'doc_id']].reset_index()
    f07k.insert(1, 'row_fitted', Bm.loc[keepB, 'row_fitted'].values)
    f07k.to_csv(O / '07_filtered/abstracts_topic_filtered.csv', index=False)
    dkB, tiB = build_phase(
        '2B', di09, Bm['doc_id'].values, keepB, pd.read_csv(B / '09_train_rerun/topic_info_rerun.csv'),
        pd.read_csv(B / '10_label_topics/topic_labels_llm_rerun.csv'),
        pd.read_csv(B / '10_label_topics/topic_info_with_llm_rerun.csv'),
        np.load(B / '08_re_embed/embeddings_rerun.npy'), [O / '09_train_rerun', O / '10_label_topics'],
        ['document_info_rerun.csv', 'topic_info_rerun.csv', 'topic_info_with_llm_rerun.csv', 'topic_labels_llm_rerun.csv'])

    # ------------------------------------------------------------ token counts (harmonized text)
    from transformers import AutoTokenizer
    tz = AutoTokenizer.from_pretrained(a.model_name)
    n_tok = lambda s: s.fillna('').astype(str).apply(lambda t: len(tz(t, add_special_tokens=True, truncation=False)['input_ids']))
    longA = int((n_tok(dkA['Document']) > a.max_tokens).sum())
    longB = int((n_tok(dkB['Document']) > a.max_tokens).sum())
    log.info(f'  Abstracts > {a.max_tokens} tokens (harmonized text): phase 2A {longA:,} / {len(dkA):,}; '
             f'phase 2B {longB:,} / {len(dkB):,}')

    summary = {
        'harmonized_corpus': int(len(harm)),
        'filter01_on_harmonized': {'risk_marker': int(risk_h.sum()), 'exclusion_terms': int(excl_h.sum()),
                                   'both_criteria': int(len(pass_h))},
        'phase2A': {'fitted': int(len(A)), 'after_qc': int(keepA.sum()),
                    'removed_by_reason': A.loc[~keepA, 'qc_reason'].value_counts().to_dict(),
                    'abstracts_gt_max_tokens': longA},
        'newly_passing_not_included': int(len(newly)),
        'curation_07': {'removed_topics': len(removed07),
                        'documents_removed_after_qc': int(keepA.sum() - keepB.sum())},
        'phase2B': {'fitted': int(len(Bm)), 'after_qc': int(keepB.sum()),
                    'removed_by_reason': Bm.loc[~keepB, 'qc_reason'].value_counts().to_dict(),
                    'abstracts_gt_max_tokens': longB},
        'max_tokens': a.max_tokens, 'tokenizer': a.model_name,
    }
    json.dump(summary, open(O / 'qc_summary.json', 'w'), indent=2)
    log.info(f"  Saved: {O / 'qc_summary.json'}")
    log.info('STEP 11 COMPLETED SUCCESSFULLY')
    return 0


if __name__ == '__main__':
    sys.exit(main())
