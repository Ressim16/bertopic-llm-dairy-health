#!/usr/bin/env python3
"""
Step 00_03: Data Preprocessing & Source Harmonization (PubMed / Scopus)

Takes the output of Step 00_02 (TF-IDF auto-deduplicated, 2000-2025) and
produces ONE harmonized dataset in which PubMed and Scopus records share the
same columns and the same text conventions, free of residual duplicates and
aberrant records.

Every rule below was motivated by the exploratory analysis of the 00_02 output
(divergences are re-measured before/after at each run, see eda_report.txt):

  A. IDENTIFIERS        PMID / Scopus EID / Scopus document type recovered from
                        the raw exports (exact Title+Abstract join).
  B. COMMON COLUMNS     doc_id, source, PMID, DOI, first_author, Title, Abstract,
                        Year, Journal (+ documented source-specific columns).
  C. TEXT (Title/Abstract)
     C1 encoding repair     mojibake (cp1252/UTF-8: "Ã±", "â€™"), U+FFFD, lost
                            ligatures/apostrophes ("in?uenced", "cow?s")
     C2 markup              HTML tags/entities (PubMed <sub>, &lt;), LaTeX
     C3 foreign segments    non-Latin-script translations appended to English
                            abstracts (Cyrillic/CJK); foreign-language sentence
                            blocks (bilingual abstracts)
     C4 boilerplate         copyright/publisher statements (Scopus ~16%),
                            "(Figure presented.)", "[...]" stubs, URLs/e-mails
     C5 section labels      PubMed "\\nRESULTS:" vs Scopus "Results:"
     C6 ASCII harmonization Greek letters spelled out (beta-lactamase, TNF-alpha),
                            mu-units (ug), Latin-substituted Greek in Scopus
                            ("b-lactamase"), Cyrillic/Greek homoglyphs, typographic
                            dashes/quotes/spaces, symbols (>=, +/-), accents folded.
                            Motivation: the BERTopic CountVectorizer (step 05,
                            token_pattern [a-zA-Z]...) silently drops non-ASCII
                            letters: "TNF-α" -> "TNF-", "β-lactamase" -> "lactamase".
     C7 titles              trailing period (PubMed 98.5% vs Scopus 0.5%),
                            PubMed "[translated title]." brackets
  D. EXCLUSIONS         errata/corrigenda/retractions, non-articles (NCBI
                        Bookshelf entries, Scopus Book/Book Chapter), abstracts
                        < 30 or > 1000 words, non-English abstracts.
  E. RESIDUAL DEDUP     00_02 was calibrated for precision >= 0.99 (recall 0.47);
                        identifier-based cross-source matching (DOI, PMID) and
                        exact normalized Title+Abstract matching are applied, each
                        pair is logged with the TF-IDF cosine 00_02 assigned to it.

Inputs:
    - merged_cleaned_auto_dedup_af_2000.csv (Step 00_02 output)
    - raw PubMed / Scopus exports (identifier enrichment)

Outputs (output dir):
    - merged_harmonized.csv          : harmonized dataset (input of 01_filter)
    - preprocessing_statistics.json  : machine-readable statistics
Outputs (log dir):
    - 00_03_preprocessing.log        : full execution log
    - eda_report.txt                 : human-readable before/after EDA report
    - eda_source_comparison.csv      : per-source indicator table before/after
    - removed_records.csv            : every removed record + reason (+ kept twin)
    - duplicate_pairs.csv            : every duplicate pair, rule, 00_02 cosine
    - text_changes_log.csv           : every text modification (rule, removed text)
    - char_mapping_log.csv           : every non-ASCII character -> replacement

Author: Reda Zahri
Date: 2026
"""

import argparse
import ast
import html
import json
import logging
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


# ============================================================
# LOGGING CONFIGURATION
# ============================================================

def configure_logging(log_file: Path = None) -> logging.Logger:
    """Configure logging with file and console output."""
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, mode='w'))

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=handlers,
        force=True
    )
    return logging.getLogger(__name__)


def section(logger: logging.Logger, title: str) -> None:
    logger.info("")
    logger.info("=" * 70)
    logger.info(title)
    logger.info("=" * 70)


# ============================================================
# PATTERNS - C1 ENCODING REPAIR
# ============================================================

_CP1252_HIGH = '€‚ƒ„…†‡ˆ‰Š‹ŒŽ‘’“”•–—˜™š›œžŸ'
# Lead bytes restricted to those observed in the corpus (\u00c2, \u00c3, \u00e2, \u00ce, \u00cf): legitimate
# Latin-1 letters followed by e.g. a no-break space ("\u00d7\xa0") must NOT be re-decoded.
MOJIBAKE_PATTERN = re.compile(rf'[\u00c2\u00c3\u00e2\u00ce\u00cf](?:[\u0080-\u00bf]|[{_CP1252_HIGH}])+')
# A repair is accepted only if it yields Latin / Greek / punctuation / currency characters
MOJIBAKE_VALID_RESULT = re.compile(r'^[\u00a0-\u024f\u0370-\u03ff\u2000-\u206f\u20ac]+$')
MOJIBAKE_TRUNCATED = re.compile(r'\u00e2\u20ac(?![\u0080-\u00bf' + _CP1252_HIGH + r'])')
MOJIBAKE_NBSP = re.compile(r'Â(?=[\s±=])')
LOST_CHAR_IN_WORD = re.compile(r'(?<![\w/.=&%-])([A-Za-z]+)\?([A-Za-z]+)\b')
LIGATURE_CANDIDATES = ['fi', 'fl', 'ff', 'ffi', 'ffl']

# ============================================================
# PATTERNS - C2 MARKUP
# ============================================================

# Real markup tags only (whitelist) - avoids eating "p <or" / "<LOQ" in text
HTML_TAG_PATTERN = re.compile(
    r'</?\s*(?:sub|sup|inf|i|b|u|em|strong|br|p|span|scp|sc|small|italic|bold|'
    r'mml:[a-z]+|math)\b[^<>]{0,200}>',
    re.IGNORECASE
)
LATEX_PATTERN = re.compile(r'\$\$.*?\$\$', re.DOTALL)

# ============================================================
# PATTERNS - C3 FOREIGN SEGMENTS
# ============================================================

NON_LATIN_LETTER = re.compile(r'[\u0400-\u04ff\u0590-\u06ff\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]')
SENTENCE_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÀÂÊÔÃÕÇÜÖÄ¿¡])')

EN_STOP = set("the of and in to a is was were for with on that by as are from at this "
              "be an or which these it not have has been than between we our".split())
# Foreign stopwords that are NOT English words (no 'die', 'la', 'le', 'el', 'se', 'um'...)
FOREIGN_STOP = set(
    # de
    "der das und ist mit von den dem zu ein eine nicht auf für bei sich wurde wurden "
    "einer eines werden oder auch nach "
    # fr
    "les des est dans une pour sur par avec du au aux sont été cette qui ont "
    # es / pt / it
    "los las del que con por para una como fue más este esta entre sus "
    "os das dos em uma não foi ao foram della nel che sono gli"
    .split()
)

# ============================================================
# PATTERNS - C4 BOILERPLATE
# ============================================================

# Copyright / publisher statement running to the end of the abstract.
# "©" must be followed by a year, "the author(s)", or a capitalized word, so that
# trademarks such as "FAMACHA© score" or "Simulator©." are preserved.
COPYRIGHT_PATTERN = re.compile(
    r'(?:^|(?<=[.!?\]\)])\s*|\s)'
    r'(?:Crown\s+)?(?:Copyright\s*(?:©|\([cC]\))?|©|\([cC]\)(?=\s*\d{4}))\s*'
    r'(?:\d{4}|[Tt]he\s+[Aa]uthor|[A-Z])'
    r'.*$',
    re.DOTALL
)
PSYCINFO_PATTERN = re.compile(r'\(?\s*PsycI(?:NFO|nfo)\s+Database\s+Record[^)]*\)?\s*\.?\s*$')

PLACEHOLDER_PATTERNS = {
    'figure_presented': re.compile(r'\(\s*Figure\s+presented\.?\s*\)\s*\.?', re.IGNORECASE),
    'table_presented': re.compile(r'\(\s*Table\s+presented\.?\s*\)\s*\.?', re.IGNORECASE),
    'ellipsis_stub': re.compile(r'\s*\[\s*(?:\.\.\.|…)\s*\]'),
}
URL_PATTERN = re.compile(r'(?:https?://|www\.)[^\s<>"]+[^\s<>".,;:)\]]')
EMAIL_PATTERN = re.compile(r'\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b')

# ============================================================
# PATTERNS - C5 SECTION LABELS
# ============================================================

# A label = 1..7 tokens from the vocabulary below, followed by ":" at text start,
# after a newline, or after a sentence end. Vocabulary built from the label
# inventory observed in both sources (see eda_report / log).
LABEL_CORE = (
    'background|backgrounds|introduction|objective|objectives|aim|aims|purpose|'
    'method|methods|methodology|methodologies|materials?|results?|conclusions?|'
    'discussion|findings|design|settings?|participants|subjects|patients|animals|'
    'procedures?|interpretation|significance|implications?|relevance|context|'
    'importance|summary|abstract|unlabelled|unlabeled|measurements|measures|'
    'outcomes?|registration|sources|presentation|description|limitations|scope|'
    'approach|originality|value|hypothesis|rationale|interventions?|highlights|'
    'funding|applications?|information|selection|criteria|synthesis|extraction|'
    'analysis|evidence|review|study|trial|case|data|search|perspectives?|'
    'goals?|problem|question|setting|population|sample|exposures?|impact'
)
LABEL_FILLER = (
    'and|&|of|the|for|to|in|main|key|recent|clinical|practical|principal|primary|'
    'secondary|simple|graphical|supplementary|study|number|research|this|'
    'eligibility|statistical|future|general|specific|brief|plain|language|'
    'objective|purpose'
)
_LABEL_TOKEN = rf'(?:{LABEL_CORE}|{LABEL_FILLER})'
SECTION_LABEL_PATTERN = re.compile(
    rf'(?:^|(?<=\n)|(?<=[.!?])\s+)\s*'
    rf'((?:{_LABEL_TOKEN})(?:[\s/,&-]+(?:{_LABEL_TOKEN})){{0,6}})'
    rf'\s*:\s*',
    re.IGNORECASE
)
LABEL_CORE_RE = re.compile(rf'\b(?:{LABEL_CORE})\b', re.IGNORECASE)

# ============================================================
# PATTERNS - C6 ASCII HARMONIZATION
# ============================================================

GREEK_NAMES = {
    'α': 'alpha', 'β': 'beta', 'γ': 'gamma', 'δ': 'delta', 'ε': 'epsilon', 'ϵ': 'epsilon',
    'ζ': 'zeta', 'η': 'eta', 'θ': 'theta', 'ϑ': 'theta', 'ι': 'iota', 'κ': 'kappa',
    'λ': 'lambda', 'μ': 'mu', 'ν': 'nu', 'ξ': 'xi', 'ο': 'o', 'π': 'pi', 'ρ': 'rho',
    'σ': 'sigma', 'ς': 'sigma', 'τ': 'tau', 'υ': 'upsilon', 'φ': 'phi', 'ϕ': 'phi',
    'χ': 'chi', 'ψ': 'psi', 'ω': 'omega',
    'Γ': 'Gamma', 'Δ': 'Delta', 'Θ': 'Theta', 'Λ': 'Lambda', 'Ξ': 'Xi', 'Π': 'Pi',
    'Σ': 'Sigma', 'Φ': 'Phi', 'Ψ': 'Psi', 'Ω': 'Omega', '∆': 'Delta', 'Ω': 'Omega',
    'µ': 'mu',  # micro sign
}
# Uppercase Greek letters identical to Latin ones are encoding homoglyphs
# ("retinoid Χ receptor" = X receptor)
GREEK_HOMOGLYPHS = dict(zip('ΑΒΕΖΗΙΚΜΝΟΡΤΥΧ', 'ABEZHIKMNOPTYX'))
CYRILLIC_HOMOGLYPHS = dict(zip('аеорсухіјѕкАВСЕНІКМОРТХ', 'aeopcyxijskABCEHIKMOPTX'))
HOMOGLYPH_WORD = re.compile(r'\b\w*(?:[A-Za-z][\u0400-\u04ff]|[\u0400-\u04ff][A-Za-z])\w*\b')
MU_UNIT = re.compile(r'[µμ](?=(?:g|l|L|m|M|mol|mmol|s|A|V|W|Pa|Ci|Sv|U|IU|S|kat|eq|Eq)\b)')

# Scopus sometimes replaced Greek letters with Latin ones ("b-lactamase").
# Restricted to compounds where a Latin single-letter prefix never exists.
_GREEK_COMPOUNDS = (
    'lactams?|lactamases?|caseins?|lactoglobulins?|lactalbumins?|tocopherols?|glucans?|'
    'carotenes?|hydroxybutyrates?|hydroxybutyric|galactosidases?|glucosidases?|'
    'glucuronidases?|amylases?|defensins?|interferons?|aminobutyric|synucleins?|'
    'tubulins?|cyclodextrins?|linolenic|endorphins?|hemolysins?|haemolysins?|'
    'toxins?|globulins?|agonists?|blockers?|adrenergic'
)
LATIN_GREEK_LOWER = re.compile(rf'\b([abgk])-(?=(?:{_GREEK_COMPOUNDS})\b)')
LATIN_GREEK_UPPER = re.compile(rf'\b([ABGK])-(?=(?:{_GREEK_COMPOUNDS.upper().replace("S?", "S?")})\b)')
LATIN_GREEK_MAP = {'a': 'alpha', 'b': 'beta', 'g': 'gamma', 'k': 'kappa'}

SYMBOL_MAP = {
    # spaces / invisible
    '\u00a0': ' ', '\u1680': ' ', '\u2000': ' ', '\u2001': ' ', '\u2002': ' ', '\u2003': ' ',
    '\u2004': ' ', '\u2005': ' ', '\u2006': ' ', '\u2007': ' ', '\u2008': ' ', '\u2009': ' ',
    '\u200a': ' ', '\u202f': ' ', '\u205f': ' ', '\u3000': ' ',
    '\u200b': '', '\u200c': '', '\u200d': '', '\u2060': '', '\ufeff': '', '\u00ad': '',
    # dashes / quotes
    '‐': '-', '‑': '-', '‒': '-', '–': '-', '—': '-', '―': '-',
    '−': '-', '⁃': '-', '﹣': '-', '－': '-',
    '‘': "'", '’': "'", '‚': "'", '‛': "'", '′': "'", '´': "'",
    '`': "'", 'ʼ': "'", 'ʹ': "'",
    '“': '"', '”': '"', '„': '"', '‟': '"', '″': '"',
    '«': '"', '»': '"', '‹': "'", '›': "'",
    '…': '...',
    # math / units
    '±': '+/-', '∓': '-/+', '≥': '>=', '≤': '<=', '≧': '>=', '≦': '<=', '⩾': '>=', '⩽': '<=',
    '≠': '!=', '≈': '~', '∼': '~', '≃': '~', '≅': '~', '×': 'x', '÷': '/', '∕': '/', '⁄': '/',
    '·': '.', '⋅': '.', '∙': '.', '•': ' ', '◦': ' ', '▪': ' ', '■': ' ', '●': ' ',
    '°': ' degrees ', '℃': ' degrees C', '‰': ' per mille', '∑': 'sum', '√': 'sqrt',
    '∞': 'infinity', '∝': ' proportional to ', '≪': '<<', '≫': '>>', '→': '->', '←': '<-',
    '↔': '<->', '⇒': '=>', '↑': ' increased ', '↓': ' decreased ', '∗': '*', '⁎': '*',
    '∶': ':', '¦': '|', '§': 'section ', '♀': 'female', '♂': 'male', '¬': '',
    # look-alikes found in the corpus ("p˂0.05", "p⟨0.05", "ƞg/ml", "Ʃ6-PCBs")
    '˂': '<', '˃': '>', '⟨': '<', '⟩': '>', '〈': '<', '〉': '>', '∈': ' in ', 'ʺ': '"',
    '‖': '||', '℞': 'Rx', '▸': ' ', 'ƞ': 'n', 'Ʃ': 'Sigma',
    # currencies
    '€': 'EUR ', '£': 'GBP ', '¥': 'JPY ', '₹': 'INR ', '₦': 'NGN ',
    # marks removed
    '©': '', '®': '', '™': '', '†': '', '‡': '', '¶': '', '✓': '', '✔': '', '★': '*', '☆': '*',
    # letters without NFKD decomposition
    'ß': 'ss', 'æ': 'ae', 'Æ': 'AE', 'ø': 'o', 'Ø': 'O', 'œ': 'oe', 'Œ': 'OE', 'ł': 'l',
    'Ł': 'L', 'đ': 'd', 'Đ': 'D', 'þ': 'th', 'Þ': 'Th', 'ð': 'd', 'ı': 'i', 'ĸ': 'k',
}
_ASCII_CACHE = {}


def ascii_char(ch: str) -> str:
    """Deterministic replacement of a single non-ASCII character."""
    if ch in _ASCII_CACHE:
        return _ASCII_CACHE[ch]
    if ch in SYMBOL_MAP:
        rep = SYMBOL_MAP[ch]
    elif ch in GREEK_NAMES:
        rep = GREEK_NAMES[ch]
    else:
        # compatibility forms (superscripts, fullwidth, ligatures, fractions)
        rep = unicodedata.normalize('NFKC', ch)
        if rep != ch and not rep.isascii():
            rep = ''.join(ascii_char(c) if not c.isascii() else c for c in rep)
        elif rep == ch:
            # accented letters: strip combining marks
            dec = ''.join(c for c in unicodedata.normalize('NFKD', ch) if not unicodedata.combining(c))
            rep = dec if dec.isascii() and dec else ''
    _ASCII_CACHE[ch] = rep
    return rep


# ============================================================
# PATTERNS - D EXCLUSIONS
# ============================================================

NOTICE_TITLE_PATTERN = re.compile(
    r'^\s*\[?\s*(?:erratum|errata|corrigendum|corrigenda|'
    r'(?:author\s+|publisher\s*\'?s?\s+)?correction\s*(?::|to\b)|'
    r'retraction|retracted|withdrawn\s*:|withdrawal\s*:|'
    r'expression\s+of\s+concern|notice\s+of\s+retraction)',
    re.IGNORECASE
)
NOTICE_ABSTRACT_PATTERN = re.compile(
    r'^\s*\[?\s*(?:this\s+(?:corrects|retracts)\s+the\s+article|'
    r'the\s+authors?\s+(?:wish|would\s+like)\s+to\s+make\s+the\s+following\s+correction|'
    r'this\s+article\s+has\s+been\s+(?:retracted|withdrawn)|'
    r'text\s+correction)',
    re.IGNORECASE
)
EXCLUDED_SCOPUS_SUBTYPES_DEFAULT = 'Erratum,Retracted'
NON_ARTICLE_SCOPUS_SUBTYPES_DEFAULT = 'Book,Book Chapter'
# NCBI Bookshelf collections indexed in PubMed (encyclopedic entries, not articles)
BOOKSHELF_JOURNAL_PATTERN = re.compile(
    r'^(?:StatPearls|Drugs and Lactation Database|GeneReviews|LiverTox|Bookshelf|'
    r'Probe Reports from the NIH|Assay Guidance Manual|Endotext|Madame Curie Bioscience)',
    re.IGNORECASE
)


# ============================================================
# EDA INDICATORS
# ============================================================

GREEK_SYMBOLS = ''.join(k for k in GREEK_NAMES if k not in '∆µ')
EDA_INDICATORS = {
    'abstract_non_ascii_char':   ('Abstract', re.compile(r'[^\x00-\x7f]')),
    'abstract_greek_symbol':     ('Abstract', re.compile(f'[{GREEK_SYMBOLS}µ]')),
    'abstract_greek_spelled':    ('Abstract', re.compile(r'(?i)(?:\b|(?<=[-\d]))(?:alpha|beta|gamma|delta|kappa)(?:\b|(?=[-\d]))')),
    'abstract_latin_for_greek':  ('Abstract', LATIN_GREEK_LOWER),
    'abstract_mojibake':         ('Abstract', MOJIBAKE_PATTERN),
    'abstract_replacement_char': ('Abstract', re.compile('�')),
    'abstract_lost_char_in_word': ('Abstract', LOST_CHAR_IN_WORD),
    'abstract_cyrillic_cjk':     ('Abstract', NON_LATIN_LETTER),
    'abstract_typographic_dash_quote': ('Abstract', re.compile('[\u2010-\u2015−‘’“”]')),
    'abstract_unicode_space':    ('Abstract', re.compile('[\u00a0\u2000-\u200b\u202f\u205f\u3000\ufeff]')),
    'abstract_html_tag':         ('Abstract', HTML_TAG_PATTERN),
    'abstract_html_entity':      ('Abstract', re.compile(r'&(?:[a-zA-Z]{2,8}|#\d{2,5}|#x[0-9a-fA-F]{2,4});')),
    'abstract_copyright':        ('Abstract', COPYRIGHT_PATTERN),
    'abstract_section_label':    ('Abstract', SECTION_LABEL_PATTERN),
    'abstract_newline_tab':      ('Abstract', re.compile(r'[\n\r\t]')),
    'abstract_url_email':        ('Abstract', re.compile(r'https?://|www\.|@[\w-]+\.\w')),
    'abstract_figure_presented': ('Abstract', PLACEHOLDER_PATTERNS['figure_presented']),
    'abstract_ellipsis_stub':    ('Abstract', PLACEHOLDER_PATTERNS['ellipsis_stub']),
    'title_non_ascii_char':      ('Title', re.compile(r'[^\x00-\x7f]')),
    'title_trailing_period':     ('Title', re.compile(r'(?<!\.)\.\s*$')),
    'title_bracketed':           ('Title', re.compile(r'^\s*\[.*\]\s*\.?\s*$')),
    'title_html_tag':            ('Title', HTML_TAG_PATTERN),
    'title_all_caps':            ('Title', re.compile(r'^[^a-z]{20,}$')),
}


def compute_eda(df: pd.DataFrame, stage: str) -> pd.DataFrame:
    """Per-source indicator table (% of records unless stated)."""
    rows = []
    for src, d in df.groupby('source'):
        n = len(d)
        row = {'stage': stage, 'source': src, 'n_records': n}
        for name, (col, pat) in EDA_INDICATORS.items():
            hits = d[col].fillna('').astype(str).apply(lambda t: bool(pat.search(t))).sum()
            row[f'{name}_pct'] = round(100 * hits / n, 3) if n else 0.0
        words = d['Abstract'].fillna('').astype(str).str.split().str.len()
        row['abstract_words_mean'] = round(words.mean(), 1)
        row['abstract_words_median'] = float(words.median())
        row['abstract_words_p01'] = float(words.quantile(0.01))
        row['abstract_words_p99'] = float(words.quantile(0.99))
        row['abstract_words_max'] = int(words.max())
        row['abstract_words_lt30_n'] = int((words < 30).sum())
        row['abstract_words_gt1000_n'] = int((words > 1000).sum())
        for c in ['DOI', 'PMID', 'Title', 'Abstract', 'first_author', 'Authors', 'Journal', 'Year']:
            if c in d.columns:
                row[f'missing_{c}_pct'] = round(100 * d[c].isna().mean(), 3)
        doi = d['DOI'].dropna().astype(str)
        row['doi_has_uppercase_pct'] = round(100 * doi.str.contains('[A-Z]').mean(), 3) if len(doi) else 0.0
        row['year_format'] = '|'.join(
            d['Year'].astype(str).str.replace(r'\d', '9', regex=True).value_counts().head(3).index)
        rows.append(row)
    return pd.DataFrame(rows)


def log_eda(eda: pd.DataFrame, logger: logging.Logger) -> None:
    t = eda.set_index('source').drop(columns=['stage']).T
    for line in t.to_string().splitlines():
        logger.info("  " + line)


# ============================================================
# A. ENRICHMENT FROM RAW EXPORTS
# ============================================================

def enrich_identifiers(df, pubmed_raw, scopus_raw, logger):
    """Recover PMID (PubMed), EID / pubmed_id / document type (Scopus) by exact
    Title+Abstract join on the raw exports (00_02 kept the first exact copy)."""
    df = df.copy()
    df['_row'] = np.arange(len(df))
    for c in ['PMID', 'scopus_eid', 'scopus_pmid', 'scopus_doc_type']:
        df[c] = pd.NA
    key = ['Title', 'Abstract']

    p = pd.read_csv(pubmed_raw, usecols=['Title', 'Abstract', 'Link'])
    p['PMID'] = p['Link'].astype(str).str.extract(r'(\d+)/?\s*$')[0]
    p = p.drop_duplicates(subset=key, keep='first')
    m = df.loc[df.source == 'pubmed', key + ['_row']].merge(p[key + ['PMID']], on=key, how='left')
    df.loc[m['_row'].values, 'PMID'] = m['PMID'].values
    logger.info(f"  PubMed: PMID recovered for {m['PMID'].notna().sum():,} / {len(m):,} records")

    s = pd.read_csv(scopus_raw, usecols=['title', 'abstract', 'eid', 'pubmed_id', 'subtypeDescription'])
    s = s.rename(columns={'title': 'Title', 'abstract': 'Abstract'})
    s = s.drop_duplicates(subset=key, keep='first')
    s['scopus_pmid'] = (pd.to_numeric(s['pubmed_id'], errors='coerce').astype('Int64')
                        .astype('string'))
    m = df.loc[df.source == 'scopus', key + ['_row']].merge(
        s[key + ['eid', 'scopus_pmid', 'subtypeDescription']], on=key, how='left')
    df.loc[m['_row'].values, 'scopus_eid'] = m['eid'].values
    df.loc[m['_row'].values, 'scopus_pmid'] = m['scopus_pmid'].values
    df.loc[m['_row'].values, 'scopus_doc_type'] = m['subtypeDescription'].values
    logger.info(f"  Scopus: EID recovered for {m['eid'].notna().sum():,} / {len(m):,} records; "
                f"pubmed_id present for {m['scopus_pmid'].notna().sum():,}")
    logger.info("  Scopus document types (subtypeDescription):")
    for k, v in m['subtypeDescription'].value_counts(dropna=False).items():
        logger.info(f"    {str(k):20s} {v:>7,}")
    logger.info("  NOTE: PubMed export has no publication-type field (scopus_doc_type is Scopus-only).")
    return df.drop(columns=['_row'])


# ============================================================
# B. METADATA HARMONIZATION (common columns)
# ============================================================

def parse_year(val):
    if pd.isna(val):
        return pd.NA
    m = re.search(r'(19|20)\d{2}', str(val))
    return int(m.group()) if m else pd.NA


def to_ascii_simple(text: str) -> str:
    return ''.join(c if c.isascii() else ascii_char(c) for c in unicodedata.normalize('NFC', text))


def normalize_person(name: str):
    """'Nikbakht Brujeni G' / 'Queiroz O.C.M.' / 'Käck M.' -> 'Nikbakht Brujeni G' / 'Queiroz OCM' / 'Kack M'."""
    if not isinstance(name, str) or not name.strip():
        return pd.NA
    name = re.sub(r'\s+', ' ', to_ascii_simple(name)).strip()
    toks = name.split()
    if len(toks) >= 2 and re.fullmatch(r'(?:[A-Z][.-]{0,2})+', toks[-1]):
        return f"{' '.join(toks[:-1])} {re.sub(r'[^A-Z]', '', toks[-1])}"
    return name  # collective author / unparsable: kept as-is


def parse_authors(val, source):
    if not isinstance(val, str) or not val.strip():
        return []
    if source == 'pubmed' and val.strip().startswith('['):
        try:
            return [str(a).strip() for a in ast.literal_eval(val) if str(a).strip()]
        except (ValueError, SyntaxError):
            pass
    return [a.strip() for a in val.split(';') if a.strip()]


def harmonize_metadata(df, logger):
    df = df.copy()

    raw_year = df['Year'].copy()
    df['Year'] = df['Year'].apply(parse_year).astype('Int64')
    df['scopus_cover_date'] = raw_year.where(df.source == 'scopus')
    logger.info(f"  Year: integer YYYY (PubMed '2025.0' / Scopus 'YYYY-MM-DD'); unparsable: "
                f"{df['Year'].isna().sum():,}. Scopus full cover date kept in scopus_cover_date.")

    before = df['DOI'].copy()
    doi = df['DOI'].astype('string').str.strip().str.lower()
    doi = doi.str.replace(r'^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)', '', regex=True)
    doi = doi.where(doi.str.match(r'^10\.\d{4,9}/\S+$', na=False))
    df['DOI'] = doi
    n_changed = (before.astype('string').ne(df['DOI']).fillna(True) & before.notna()).sum()
    logger.info(f"  DOI: lowercased/stripped {n_changed:,} values (DOIs are case-insensitive); "
                f"invalid -> NA: {(before.notna() & df['DOI'].isna()).sum():,}")

    lists = [parse_authors(a, s) for a, s in zip(df['Authors'], df['source'])]
    df['first_author'] = [normalize_person(l[0]) if l else pd.NA for l in lists]
    df['pubmed_authors_full'] = ['; '.join(normalize_person(a) for a in l) if (l and s == 'pubmed') else pd.NA
                                 for l, s in zip(lists, df['source'])]
    logger.info("  first_author: common column, format 'Surname INITIALS' (ASCII, no dots) for both sources")
    logger.info("  pubmed_authors_full: PubMed-only (Scopus export provides only the first author)")
    logger.info(f"  Missing first author: {df[df.first_author.isna()].groupby('source').size().to_dict()}")

    df['Journal'] = df['Journal'].astype('string').map(
        lambda j: re.sub(r'\s+', ' ', to_ascii_simple(j)).strip() if isinstance(j, str) else j)
    logger.info("  Journal: ASCII + whitespace normalized. RESIDUAL DIVERGENCE: PubMed = NLM ISO "
                "abbreviation ('J Dairy Sci'), Scopus = full title ('Journal of Dairy Science').")

    df['PMID'] = df['PMID'].astype('string')
    sc = df.source == 'scopus'
    df.loc[sc, 'PMID'] = df.loc[sc, 'scopus_pmid']
    logger.info(f"  PMID: common column (PubMed native; Scopus 'pubmed_id' when present: "
                f"{df.loc[sc, 'PMID'].notna().sum():,} / {sc.sum():,})")
    return df.drop(columns=['scopus_pmid', 'Authors'])


def assign_doc_ids(df, logger):
    ids = []
    for i, (src, pmid, eid) in enumerate(zip(df['source'], df['PMID'], df['scopus_eid'])):
        if src == 'pubmed' and pd.notna(pmid):
            ids.append(f'pm_{pmid}')
        elif src == 'scopus' and pd.notna(eid):
            ids.append(f'sc_{eid}')
        else:
            ids.append(f'{src[:2]}_row{i}')
    df = df.copy()
    df['doc_id'] = ids
    dup = df['doc_id'].duplicated(keep=False)
    if dup.any():
        logger.warning(f"  {dup.sum()} non-unique doc_ids -> suffixed with row index")
        df.loc[dup, 'doc_id'] = df.loc[dup, 'doc_id'] + '_r' + df.index[dup].astype(str)
    logger.info(f"  doc_id: pm_<PMID> / sc_<EID>; fallback row ids: {df['doc_id'].str.contains('_row').sum():,}")
    return df


# ============================================================
# C. TEXT HARMONIZATION
# ============================================================

class TextCleaner:
    """Applies rules C1-C7, records every change and every character mapping."""

    def __init__(self, vocabulary: Counter, min_words: int):
        self.vocab = vocabulary
        self.min_words = min_words
        self.char_counter = Counter()   # (source, field, char, replacement) -> n
        self.source = None
        self.field = None
        self.last_nonlatin_ratio = 0.0

    # ---------------- helpers
    @staticmethod
    def _apply(text, rule, pattern, repl, changes):
        found = [m.group(0).strip() for m in pattern.finditer(text)]
        if not found:
            return text
        changes.append((rule, len(found), '|'.join(found)[:300]))
        return pattern.sub(repl, text)

    # ---------------- C1
    def repair_encoding(self, text, changes):
        def fix(m):
            s = m.group(0)
            for enc in ('cp1252', 'latin-1'):
                try:
                    dec = s.encode(enc).decode('utf-8')
                except (UnicodeEncodeError, UnicodeDecodeError):
                    continue
                if MOJIBAKE_VALID_RESULT.match(dec):
                    return dec
            return s
        found = MOJIBAKE_PATTERN.findall(text) + MOJIBAKE_NBSP.findall(text) + MOJIBAKE_TRUNCATED.findall(text)
        new = MOJIBAKE_PATTERN.sub(fix, text)
        new = MOJIBAKE_NBSP.sub('', new)
        new = MOJIBAKE_TRUNCATED.sub('"', new)
        if new != text:
            changes.append(('mojibake_repair', len(found), '|'.join(found)[:300]))
        text = new

        if '�' in text:
            new = re.sub(r'�\?', '"', text)
            new = re.sub(r'(?<=[A-Za-z])�(?=[st]\b)', "'", new)
            new = new.replace('�', '')
            changes.append(('replacement_char_repair', text.count('�'), ''))
            text = new

        def fix_lost(m):
            left, right = m.group(1), m.group(2)
            if right in ('s', 't'):       # possessive / contraction: "cow?s" -> "cow's"
                return f"{left}'{right}"
            best = max(LIGATURE_CANDIDATES,
                       key=lambda lig: self.vocab.get(f'{left}{lig}{right}'.lower(), 0))
            if self.vocab.get(f'{left}{best}{right}'.lower(), 0) >= 3:
                return f'{left}{best}{right}'
            return m.group(0)
        new = LOST_CHAR_IN_WORD.sub(fix_lost, text)
        if new != text:
            diff = [m.group(0) for m in LOST_CHAR_IN_WORD.finditer(text)]
            changes.append(('lost_char_repair', len(diff), '|'.join(diff)[:300]))
            text = new
        return text

    # ---------------- C2
    def clean_markup(self, text, changes):
        text = self._apply(text, 'html_tag', HTML_TAG_PATTERN, '', changes)
        unesc = html.unescape(html.unescape(text))
        if unesc != text:
            changes.append(('html_entity_unescape', 1, ''))
            text = HTML_TAG_PATTERN.sub('', unesc)
        return self._apply(text, 'latex_block', LATEX_PATTERN, ' ', changes)

    # ---------------- C3
    def strip_foreign_segments(self, text, changes):
        # (a) non-Latin script (Cyrillic/CJK/Arabic...) translation appended after English
        #     text: cut at the first non-Latin letter that starts a dense run
        #     (>= 4 non-Latin letters within the next 30 characters)
        for m in NON_LATIN_LETTER.finditer(text):
            if len(NON_LATIN_LETTER.findall(text[m.start():m.start() + 30])) >= 4:
                head = text[:m.start()].rstrip(' \t\n[(［（【')
                if len(head.split()) >= self.min_words:
                    changes.append(('non_latin_segment_removed', 1, text[len(head):].strip()[:300]))
                    text = head
                break
        # (b) foreign-language (Latin script) sentence block, leading or trailing
        sents = SENTENCE_SPLIT.split(text)
        if len(sents) >= 2:
            def is_foreign(s):
                w = re.findall(r'[^\W\d_]+', s.lower())
                fo = sum(x in FOREIGN_STOP for x in w)
                en = sum(x in EN_STOP for x in w)
                return fo >= 3 and fo > en
            flags = [is_foreign(s) for s in sents]
            if any(flags) and not all(flags):
                # trailing block
                k = len(flags)
                while k > 0 and flags[k - 1]:
                    k -= 1
                j = 0
                while j < len(flags) and flags[j]:
                    j += 1
                if sum(flags) == (len(flags) - k) + j:     # foreign sentences only at ends
                    kept = ' '.join(sents[j:k])
                    if len(kept.split()) >= self.min_words:
                        removed = ' '.join(sents[:j] + sents[k:])
                        changes.append(('foreign_sentences_removed', sum(flags), removed[:300]))
                        text = kept
        return text

    # ---------------- C4
    def strip_boilerplate(self, text, changes):
        # only trailing statements (last 40% of text) - mid-text "©" are trademarks
        m = next((m for m in COPYRIGHT_PATTERN.finditer(text) if m.start() >= 0.6 * len(text)), None)
        if m:
            changes.append(('copyright_statement', 1, text[m.start():].strip()[:300]))
            text = text[:m.start()]
        text = self._apply(text, 'psycinfo_statement', PSYCINFO_PATTERN, '', changes)
        for rule, pat in PLACEHOLDER_PATTERNS.items():
            text = self._apply(text, rule, pat, ' ', changes)
        text = self._apply(text, 'url', URL_PATTERN, ' ', changes)
        text = self._apply(text, 'email', EMAIL_PATTERN, ' ', changes)
        text = re.sub(r'\(\s*[,;:]?\s*\)|\[\s*\]', ' ', text)
        return text

    # ---------------- C5
    def strip_section_labels(self, text, changes):
        removed = []

        def repl(m):
            label = m.group(1)
            if not LABEL_CORE_RE.search(label) or len(label) > 70:
                return m.group(0)
            removed.append(label.strip())
            return ' ' if m.start() > 0 else ''

        new = SECTION_LABEL_PATTERN.sub(repl, text)
        if removed:
            changes.append(('section_label', len(removed), '|'.join(removed)[:300]))
        return new

    # ---------------- C6
    def to_ascii(self, text, changes):
        text = unicodedata.normalize('NFC', text)

        def homoglyph_word(m):
            return ''.join(CYRILLIC_HOMOGLYPHS.get(c, c) for c in m.group(0))
        new = HOMOGLYPH_WORD.sub(homoglyph_word, text)
        if new != text:
            changes.append(('cyrillic_homoglyph', len(HOMOGLYPH_WORD.findall(text)),
                            '|'.join(HOMOGLYPH_WORD.findall(text))[:300]))
            text = new
        new = ''.join(GREEK_HOMOGLYPHS.get(c, c) for c in text)
        if new != text:
            changes.append(('greek_homoglyph', sum(c in GREEK_HOMOGLYPHS for c in text), ''))
            text = new
        text = self._apply(text, 'mu_unit_to_u', MU_UNIT, 'u', changes)

        if not text.isascii():
            out = []
            n_greek = 0
            for c in text:
                if c.isascii():
                    out.append(c)
                    continue
                rep = ascii_char(c)
                n_greek += c in GREEK_NAMES
                self.char_counter[(self.source, self.field, c, rep)] += 1
                out.append(rep)
            changes.append(('greek_spelled_out' if n_greek else 'non_ascii_transliteration',
                            len(text) - sum(ch.isascii() for ch in text), ''))
            text = ''.join(out)

        for pat in (LATIN_GREEK_LOWER, LATIN_GREEK_UPPER):
            found = pat.findall(text)
            if found:
                text = pat.sub(lambda m: (LATIN_GREEK_MAP[m.group(1).lower()].upper()
                                          if m.group(1).isupper() else LATIN_GREEK_MAP[m.group(1)]) + '-',
                               text)
                changes.append(('latin_letter_for_greek', len(found), '|'.join(found)))
        return text

    # ---------------- whitespace
    @staticmethod
    def collapse_whitespace(text):
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\s+([.,;:!?)\]])', r'\1', text)
        text = re.sub(r'([(\[])\s+', r'\1', text)
        text = re.sub(r'\.{4,}', '...', text)
        text = re.sub(r"''(?=s\b)", "'", text)
        return text.strip()

    # ---------------- entry points
    def clean_abstract(self, text):
        changes = []
        if not isinstance(text, str):
            return text, changes
        t = self.repair_encoding(text, changes)
        t = self.clean_markup(t, changes)
        t = self.strip_foreign_segments(t, changes)
        self.last_nonlatin_ratio = (len(NON_LATIN_LETTER.findall(t))
                                    / max(len(re.findall(r'[^\W\d_]', t)), 1))
        t = self.strip_boilerplate(t, changes)
        t = self.strip_section_labels(t, changes)
        if re.search(r'[\n\r\t]', t):
            changes.append(('newline_tab', len(re.findall(r'[\n\r\t]', t)), ''))
        t = self.to_ascii(t, changes)
        return self.collapse_whitespace(t), changes

    def clean_title(self, text):
        changes = []
        if not isinstance(text, str):
            return text, changes
        t = self.repair_encoding(text, changes)
        t = self.clean_markup(t, changes)
        t = self.to_ascii(t, changes)
        t = self.collapse_whitespace(t)
        m = re.match(r'^\[(.*)\]\s*\.?$', t)
        if m:
            changes.append(('title_translation_brackets', 1, ''))
            t = m.group(1).strip()
        if re.search(r'(?<!\.)\.$', t):
            changes.append(('title_trailing_period', 1, ''))
            t = t[:-1].rstrip()
        return t, changes


def build_vocabulary(df):
    """Corpus word counts, used to choose the ligature restoring an attested word."""
    vocab = Counter()
    for t in pd.concat([df['Title'], df['Abstract']]).dropna():
        vocab.update(w.lower() for w in re.findall(r'[A-Za-z]+', t))
    return vocab


def harmonize_text(df, args, logger):
    df = df.copy()
    cleaner = TextCleaner(build_vocabulary(df), args.min_words)
    records = []
    counter = Counter()
    new_abs, new_tit, nonlatin = [], [], []
    for doc_id, src, a, t in zip(df['doc_id'], df['source'], df['Abstract'], df['Title']):
        cleaner.source = src
        cleaner.field = 'Abstract'
        cleaner.last_nonlatin_ratio = 0.0
        na, ca = cleaner.clean_abstract(a)
        nonlatin.append(cleaner.last_nonlatin_ratio)
        cleaner.field = 'Title'
        nt, ct = cleaner.clean_title(t)
        new_abs.append(na)
        new_tit.append(nt)
        for field, changes, old, new in (('Abstract', ca, a, na), ('Title', ct, t, nt)):
            for rule, n, removed in changes:
                counter[(field, rule, src)] += 1
                records.append({'doc_id': doc_id, 'source': src, 'field': field, 'rule': rule,
                                'n_occurrences': n, 'removed_or_changed_text': removed})
            if changes:
                records.append({'doc_id': doc_id, 'source': src, 'field': field, 'rule': '_TOTAL_',
                                'n_occurrences': len(changes),
                                'removed_or_changed_text': f'chars {len(old)} -> {len(new)}'})
    df['Abstract'] = new_abs
    df['Title'] = new_tit
    df['_nonlatin_ratio'] = nonlatin

    for field in ['Abstract', 'Title']:
        logger.info(f"  {field}: records modified per rule (pubmed / scopus):")
        for r in sorted({k[1] for k in counter if k[0] == field}):
            logger.info(f"    {r:30s} {counter[(field, r, 'pubmed')]:>7,} / {counter[(field, r, 'scopus')]:>7,}")
    audit = pd.DataFrame(records)
    tot = audit[audit.rule == '_TOTAL_'].groupby('field').doc_id.nunique().to_dict()
    logger.info(f"  Records with modified Abstract: {tot.get('Abstract', 0):,}; Title: {tot.get('Title', 0):,}")

    lab = audit[audit.rule == 'section_label'].removed_or_changed_text.str.split('|').explode().str.lower()
    logger.info("  Top-20 stripped section labels (lowercased):")
    for k, v in lab.value_counts().head(20).items():
        logger.info(f"    {k:40s} {v:>6,}")

    chars = pd.DataFrame([{'source': s, 'field': f, 'char': c, 'unicode_name': unicodedata.name(c, '?'),
                           'codepoint': f'U+{ord(c):04X}', 'replacement': r, 'count': n}
                          for (s, f, c, r), n in cleaner.char_counter.items()])
    if len(chars):
        top = chars.groupby(['char', 'unicode_name', 'replacement'])['count'].sum().sort_values(ascending=False)
        logger.info(f"  Distinct non-ASCII characters mapped: {chars['char'].nunique():,} "
                    f"(full table in char_mapping_log.csv). Top 25:")
        for (c, name, r), n in top.head(25).items():
            logger.info(f"    {c!r:8s} {name[:34]:34s} -> {r!r:14s} {n:>8,}")
        dropped = chars[chars.replacement == '']
        logger.info(f"  Characters with no ASCII equivalent (removed): {dropped['count'].sum():,} occurrences, "
                    f"{dropped['char'].nunique()} distinct")

    non_ascii = (~df['Abstract'].fillna('').map(str.isascii)).sum() + (~df['Title'].fillna('').map(str.isascii)).sum()
    logger.info(f"  Fields still containing non-ASCII characters after harmonization: {non_ascii}")
    return df, audit, chars


# ============================================================
# D. RECORD EXCLUSIONS
# ============================================================

_FOREIGN_STOP_ASCII = {to_ascii_simple(w) for w in FOREIGN_STOP}


def language_scores(text):
    w = re.findall(r'[a-z]+', str(text).lower())
    n = max(len(w), 1)
    return sum(x in EN_STOP for x in w) / n, sum(x in _FOREIGN_STOP_ASCII for x in w) / n


def apply_exclusions(df, args, logger):
    df = df.copy()
    reasons = pd.Series('', index=df.index)

    def flag(mask, reason):
        reasons[mask & (reasons == '')] = reason

    excl_types = [t.strip() for t in args.exclude_scopus_subtypes.split(',') if t.strip()]
    flag(df['Title'].fillna('').str.match(NOTICE_TITLE_PATTERN)
         | df['Abstract'].fillna('').str.match(NOTICE_ABSTRACT_PATTERN)
         | df['scopus_doc_type'].isin(excl_types), 'notice_erratum_retraction')

    non_article_types = [t.strip() for t in args.non_article_scopus_subtypes.split(',') if t.strip()]
    bookshelf = (df.source == 'pubmed') & df['Journal'].fillna('').str.match(BOOKSHELF_JOURNAL_PATTERN)
    flag(df['scopus_doc_type'].isin(non_article_types) | bookshelf, 'non_article_book_or_bookshelf')

    flag(df['Abstract'].isna() | (df['Abstract'].astype(str).str.strip() == ''), 'empty_abstract_after_cleaning')

    sc = df['Abstract'].fillna('').apply(language_scores)
    en, fo = sc.str[0], sc.str[1]
    flag((df['_nonlatin_ratio'] > 0.3) | ((en < args.min_english_ratio) & (fo > en)), 'non_english')

    words = df['Abstract'].fillna('').astype(str).str.split().str.len()
    flag(words < args.min_words, f'abstract_lt_{args.min_words}_words')
    flag(words > args.max_words, f'abstract_gt_{args.max_words}_words')

    excl = reasons != ''
    removed = df[excl].copy()
    removed['removal_reason'] = reasons[excl]
    removed['removal_step'] = 'exclusion'
    removed['n_words'] = words[excl]
    logger.info("  Exclusion counts (pubmed / scopus) - first matching reason, in this order:")
    for r in removed['removal_reason'].unique():
        c = removed.loc[removed.removal_reason == r, 'source'].value_counts()
        logger.info(f"    {r:34s} {c.get('pubmed', 0):>6,} / {c.get('scopus', 0):>6,}")
    nb = removed[removed.removal_reason == 'non_article_book_or_bookshelf']
    logger.info("  Non-article breakdown: " + str(
        nb.assign(k=nb.scopus_doc_type.fillna('PubMed Bookshelf: ' + nb.Journal.fillna('')))
          .k.value_counts().to_dict()))
    logger.info("  Removed records (except non-article books, see removed_records.csv):")
    for _, r in removed[removed.removal_reason != 'non_article_book_or_bookshelf'].iterrows():
        logger.info(f"    - [{r.removal_reason}] {r.doc_id} ({r.source}, {r.n_words} words): {str(r.Title)[:90]!r}")
    logger.info(f"  Total excluded: {len(removed):,}")
    return df[~excl].reset_index(drop=True), removed


# ============================================================
# E. RESIDUAL CROSS-SOURCE DEDUPLICATION
# ============================================================

class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra
            return True
        return False


def norm_key(text):
    return re.sub(r'[^a-z0-9]', '', text.lower()) if isinstance(text, str) else ''


def clean_for_tfidf_0002(text):
    """Exact copy of Step 00_02 clean_for_tfidf (to report the cosine 00_02 saw)."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKD", text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def deduplicate(df, original_abstracts, args, logger):
    """Rules: (1) same DOI across sources, (2) same PMID across sources,
    (3) identical normalized Title+Abstract (any source).
    Within-source shared DOIs are NOT duplicates (book chapters share the book DOI)."""
    df = df.reset_index(drop=True).copy()
    uf = UnionFind(len(df))
    src = df['source'].values
    pairs = []

    def cross_source(col, rule):
        n_new = 0
        d = df[df[col].notna()]
        for _, idx in d.groupby(col).indices.items():
            idx = d.index[idx].tolist()
            pm = [i for i in idx if src[i] == 'pubmed']
            sc = [i for i in idx if src[i] == 'scopus']
            if pm and sc:
                for j in sc:
                    new = uf.union(pm[0], j)
                    n_new += new
                    pairs.append((pm[0], j, rule, new))
        return n_new

    n1 = cross_source('DOI', 'same_doi')
    logger.info(f"  Rule 1 - same DOI, PubMed vs Scopus:                  {n1:>5,} new links")
    n2 = cross_source('PMID', 'same_pmid')
    logger.info(f"  Rule 2 - same PMID, PubMed vs Scopus pubmed_id:       {n2:>5,} new links")

    df['_tkey'] = df['Title'].map(norm_key)
    df['_akey'] = df['Abstract'].map(norm_key)
    n3 = 0
    sub = df[(df['_tkey'] != '') & (df['_akey'] != '')]
    for _, idx in sub.groupby(['_tkey', '_akey']).indices.items():
        idx = sub.index[idx].tolist()
        for j in idx[1:]:
            new = uf.union(idx[0], j)
            n3 += new
            pairs.append((idx[0], j, 'identical_normalized_title_abstract', new))
    logger.info(f"  Rule 3 - identical normalized Title+Abstract:        {n3:>5,} new links")

    # Keep the PubMed record (complete author list, native PMID), then the longest abstract
    df['_cluster'] = [uf.find(i) for i in range(len(df))]
    df['_prio'] = (df['source'] != 'pubmed').astype(int)
    df['_len'] = -df['Abstract'].fillna('').str.len()
    keep_idx = set(df.sort_values(['_cluster', '_prio', '_len']).drop_duplicates('_cluster').index)
    keep_of = {df.at[i, '_cluster']: i for i in keep_idx}

    df['sources_all'] = df['source']
    for c, members in df.groupby('_cluster').groups.items():
        if len(members) < 2:
            continue
        kept = keep_of[c]
        df.at[kept, 'sources_all'] = ';'.join(sorted(set(df.loc[members, 'source'])))
        for col in ['DOI', 'PMID', 'scopus_eid', 'scopus_doc_type', 'scopus_cover_date']:
            if pd.isna(df.at[kept, col]):
                vals = df.loc[members, col].dropna()
                if len(vals):
                    df.at[kept, col] = vals.iloc[0]

    # Pair audit with the TF-IDF cosine Step 00_02 would have computed (original abstracts)
    pair_df = pd.DataFrame(pairs, columns=['a', 'b', 'rule', 'new_link'])
    if len(pair_df):
        vec = TfidfVectorizer(max_df=args.tfidf_max_df, min_df=1)
        X = vec.fit_transform(original_abstracts.map(clean_for_tfidf_0002))
        ia = df.loc[pair_df.a, '_orig_row'].values
        ib = df.loc[pair_df.b, '_orig_row'].values
        pair_df['tfidf_cosine_00_02'] = np.asarray(X[ia].multiply(X[ib]).sum(1)).ravel().round(4)
        for side in ['a', 'b']:
            for col in ['doc_id', 'source', 'Year', 'DOI', 'PMID', 'Journal', 'Title']:
                pair_df[f'{side}_{col}'] = df.loc[pair_df[side], col].values
        pair_df['kept_doc_id'] = [df.at[keep_of[df.at[a, '_cluster']], 'doc_id'] for a in pair_df.a]
        pair_df['same_normalized_title'] = (df.loc[pair_df.a, '_tkey'].values == df.loc[pair_df.b, '_tkey'].values)
        pair_df['year_diff'] = (pair_df['a_Year'].astype('Int64') - pair_df['b_Year'].astype('Int64')).abs()
        pair_df = pair_df.drop(columns=['a', 'b'])

        cos = pair_df['tfidf_cosine_00_02']
        logger.info(f"  Pairs logged: {len(pair_df):,} (a pair can be found by several rules)")
        logger.info("  Why 00_02 missed them - TF-IDF cosine (00_02 method, original text; "
                    f"00_02 threshold = {args.threshold_00_02}):")
        bins = [-0.01, 0.3, 0.5, 0.7, 0.8, 0.9, args.threshold_00_02, 1.01]
        for k, v in pd.cut(cos, bins).value_counts().sort_index().items():
            logger.info(f"    cosine {str(k):18s} {v:>6,}")
        logger.info(f"  Same normalized title within pairs: {pair_df.same_normalized_title.mean():.1%}")
        yd = pair_df['year_diff'].dropna()
        logger.info(f"  Year difference within pairs: 0y={int((yd == 0).sum())}, 1y={int((yd == 1).sum())}, "
                    f">1y={int((yd > 1).sum())} (Scopus = issue cover date, PubMed = publication year)")
        above = (cos >= args.threshold_00_02).sum()
        if above:
            logger.info(f"  NOTE: {above} pairs have cosine >= threshold here. The vocabulary/IDF is fit "
                        "on the 00_02 OUTPUT (the 00_02 run used the larger pre-dedup corpus) and 00_02 "
                        "only searched the top-k nearest neighbours, so they were not linked there.")

    removed = df[~df.index.isin(keep_idx)].copy()
    removed['removal_reason'] = 'duplicate'
    removed['removal_step'] = 'deduplication'
    removed['kept_doc_id'] = [df.at[keep_of[c], 'doc_id'] for c in removed['_cluster']]
    kept_src = {df.at[i, 'doc_id']: df.at[i, 'source'] for i in keep_idx}
    logger.info(f"  Records removed as duplicates: {len(removed):,}")
    for (a, b), v in removed.groupby(['source', removed['kept_doc_id'].map(kept_src)]).size().items():
        logger.info(f"    dropped {a} record, kept {b} record: {v:,}")
    logger.info("  Duplicate pairs (kept <- dropped | rule | 00_02 cosine):")
    if len(pair_df):
        for _, r in pair_df.iterrows():
            dropped = r.b_doc_id if r.kept_doc_id == r.a_doc_id else r.a_doc_id
            logger.info(f"    {r.kept_doc_id} <- {dropped} | {r.rule} | {r.tfidf_cosine_00_02:.3f} | "
                        f"{str(r.a_Title)[:70]!r}")

    tmp = ['_tkey', '_akey', '_cluster', '_prio', '_len']
    kept = df.loc[sorted(keep_idx)].drop(columns=tmp)
    return kept.reset_index(drop=True), removed.drop(columns=tmp), pair_df


# ============================================================
# REPORT
# ============================================================

def year_gap_warnings(df):
    out = []
    t = pd.crosstab(df['Year'], df['source'])
    for src in t.columns:
        s = t[src]
        roll = s.rolling(5, center=True, min_periods=3).median()
        for y, v in s.items():
            if roll[y] > 0 and v < 0.25 * roll[y]:
                out.append(f"{src}: year {y} has only {v} records (local median {roll[y]:.0f}); the gap is "
                           "already present in the RAW export (upstream retrieval issue, not caused by "
                           "preprocessing). Relevant for any temporal analysis.")
    return out, t


def write_report(path, stats, eda_before, eda_after, args):
    def table(eda):
        return eda.set_index('source').drop(columns=['stage']).T.to_string()

    with open(path, 'w') as f:
        f.write("=" * 78 + "\n")
        f.write("STEP 00_03: DATA PREPROCESSING & SOURCE HARMONIZATION - EDA REPORT\n")
        f.write("=" * 78 + "\n\n")
        f.write(f"Input : {args.input_file}\n")
        f.write(f"Output: {args.output_dir / 'merged_harmonized.csv'}\n\n")
        f.write("RECORD FLOW\n")
        for k, v in stats['record_flow'].items():
            f.write(f"  {k:45s} {v:>8,}\n")
        f.write("\nREMOVED RECORDS BY REASON (pubmed / scopus)\n")
        for r, d in stats['removed_by_reason'].items():
            f.write(f"  {r:45s} {d.get('pubmed', 0):>6,} / {d.get('scopus', 0):>6,}\n")
        f.write("\nPER-SOURCE INDICATORS - BEFORE (00_02 output)\n")
        f.write(table(eda_before) + "\n")
        f.write("\nPER-SOURCE INDICATORS - AFTER (00_03 output)\n")
        f.write(table(eda_after) + "\n")
        f.write("\nYEAR x SOURCE (after)\n")
        f.write(stats['_year_table'] + "\n")
        f.write("\nKNOWN RESIDUAL DIVERGENCES / WARNINGS\n")
        for w in stats['warnings']:
            f.write(f"  - {w}\n")
        f.write("\nOUTPUT COLUMNS\n")
        for c, desc in stats['output_columns'].items():
            f.write(f"  - {c:22s} {desc}\n")
        f.write("\n" + "=" * 78 + "\n")


# ============================================================
# MAIN
# ============================================================

OUTPUT_COLUMNS = {
    'doc_id':              'common  - stable id: pm_<PMID> (PubMed) / sc_<EID> (Scopus)',
    'source':              'common  - source of the kept record (pubmed | scopus)',
    'sources_all':         'common  - all sources the article was found in (pubmed;scopus if duplicate)',
    'PMID':                'common  - PubMed id (PubMed native; Scopus pubmed_id when available)',
    'DOI':                 'common  - lowercase DOI',
    'first_author':        "common  - first author, 'Surname INITIALS', ASCII",
    'Title':               'common  - harmonized title (ASCII, no trailing period/brackets)',
    'Abstract':            'common  - harmonized abstract (ASCII, no labels/copyright/markup)',
    'Year':                'common  - publication year (int)',
    'Journal':             'common  - journal (PubMed: NLM abbreviation; Scopus: full title)',
    'pubmed_authors_full': 'PubMed-only - full author list (Scopus export has first author only)',
    'scopus_eid':          'Scopus-only - Scopus EID (also filled for PubMed records found in Scopus)',
    'scopus_doc_type':     'Scopus-only - Scopus subtypeDescription',
    'scopus_cover_date':   'Scopus-only - issue cover date (YYYY-MM-DD)',
}


def main():
    parser = argparse.ArgumentParser(
        description="Step 00_03: harmonize PubMed/Scopus records and log an EDA",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input-file', type=Path, required=True)
    parser.add_argument('--pubmed-raw', type=Path, required=True)
    parser.add_argument('--scopus-raw', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--log-dir', type=Path, required=True)
    parser.add_argument('--min-words', type=int, default=30)
    parser.add_argument('--max-words', type=int, default=1000)
    parser.add_argument('--min-english-ratio', type=float, default=0.10)
    parser.add_argument('--exclude-scopus-subtypes', type=str, default=EXCLUDED_SCOPUS_SUBTYPES_DEFAULT)
    parser.add_argument('--non-article-scopus-subtypes', type=str, default=NON_ARTICLE_SCOPUS_SUBTYPES_DEFAULT)
    parser.add_argument('--threshold-00-02', type=float, default=0.905,
                        help='Auto-drop threshold selected in Step 00_02 (for reporting only)')
    parser.add_argument('--tfidf-max-df', type=float, default=0.95,
                        help='Same value as Step 00_02 (for reporting the 00_02 cosine)')
    parser.add_argument('--min-year', type=int, default=2000)
    parser.add_argument('--max-year', type=int, default=2025)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(args.log_dir / "00_03_preprocessing.log")

    section(logger, "STEP 00_03: DATA PREPROCESSING & SOURCE HARMONIZATION")
    for k, v in vars(args).items():
        logger.info(f"{k:28s} {v}")

    try:
        flow = {}

        section(logger, "0. LOAD + EDA BEFORE")
        df = pd.read_csv(args.input_file, dtype={'Year': str})
        logger.info(f"Loaded {len(df):,} rows x {len(df.columns)} cols: {list(df.columns)}")
        flow['input_records'] = len(df)
        for s, c in df.source.value_counts().items():
            flow[f'input_{s}'] = int(c)
        eda_before = compute_eda(df, 'before')
        log_eda(eda_before, logger)
        df['_orig_row'] = np.arange(len(df))
        original_abstracts = df['Abstract'].copy()

        section(logger, "A. IDENTIFIER ENRICHMENT FROM RAW EXPORTS")
        df = enrich_identifiers(df, args.pubmed_raw, args.scopus_raw, logger)

        section(logger, "B. METADATA HARMONIZATION (common columns)")
        df = harmonize_metadata(df, logger)
        df = assign_doc_ids(df, logger)
        # crosswalk: row of the 00_02 input file (0-based) -> doc_id (used to link earlier pipeline outputs)
        crosswalk = df[['_orig_row', 'doc_id', 'source']].rename(columns={'_orig_row': 'row_00_02'})
        bad_year =df['Year'].isna() | (df['Year'] < args.min_year) | (df['Year'] > args.max_year)
        logger.info(f"  Year sanity check ({args.min_year}-{args.max_year}): {int(bad_year.sum())} out of range")

        section(logger, "C. TEXT HARMONIZATION (Title, Abstract)")
        df, text_audit, char_log = harmonize_text(df, args, logger)

        section(logger, "D. RECORD EXCLUSIONS")
        removed_all = []
        if bad_year.any():
            r = df[bad_year.values].assign(removal_reason='year_out_of_range', removal_step='exclusion')
            removed_all.append(r)
            df = df[~bad_year.values].reset_index(drop=True)
        df, removed_excl = apply_exclusions(df, args, logger)
        removed_all.append(removed_excl)
        flow['after_exclusions'] = len(df)

        section(logger, "E. RESIDUAL CROSS-SOURCE DEDUPLICATION")
        logger.info(f"  Motivation: 00_02 threshold {args.threshold_00_02} was selected for precision >= 0.99 "
                    "(recall 0.465 on the 270 annotated pairs), so ~half of the near-duplicates are expected "
                    "to remain. Identifier-based matching is independent of text and exact by construction.")
        df, removed_dup, pair_df = deduplicate(df, original_abstracts, args, logger)
        removed_all.append(removed_dup)
        flow['after_deduplication'] = len(df)

        section(logger, "F. FINAL DATASET & EDA AFTER")
        cols = list(OUTPUT_COLUMNS)
        df = df[cols]
        assert df['doc_id'].is_unique, "doc_id not unique"
        assert df['Abstract'].notna().all(), "missing abstracts in output"
        n_non_ascii = int((~df['Abstract'].map(str.isascii)).sum() + (~df['Title'].map(str.isascii)).sum())
        logger.info(f"  Non-ASCII Title/Abstract fields in output: {n_non_ascii}")
        eda_after = compute_eda(df, 'after')
        log_eda(eda_after, logger)
        for s, c in df.source.value_counts().items():
            flow[f'output_{s}'] = int(c)
        flow['output_found_in_both_sources'] = int((df.sources_all == 'pubmed;scopus').sum())

        warnings, ytab = year_gap_warnings(df)
        warnings += [
            "Journal names: PubMed = NLM abbreviations, Scopus = full titles (not harmonized; "
            "requires an ISSN/NLM-catalog mapping not present in the exports).",
            "Authors: Scopus provides only the first author -> 'first_author' is the common field.",
            "scopus_doc_type exists only for Scopus; PubMed non-articles are detected via NCBI Bookshelf "
            "journal names only.",
            "Year: Scopus = issue cover date, PubMed = publication year; may differ by 1 year "
            "for the same article (see duplicate_pairs.csv year_diff).",
            "Non-English detection is a stopword/script heuristic (no language-ID library in env).",
            f"{int(df.Title.str.match(r'^[^a-z]{20,}$').sum())} titles are fully upper-case (kept: titles are "
            "not embedded and case conversion would corrupt acronyms).",
        ]
        for w in warnings:
            logger.warning(f"  {w}")

        section(logger, "G. SAVE")
        out_csv = args.output_dir / "merged_harmonized.csv"
        df.to_csv(out_csv, index=False)
        logger.info(f"  Saved dataset: {out_csv} ({len(df):,} rows)")

        removed = pd.concat(removed_all, ignore_index=True).reindex(columns=[
            'removal_step', 'removal_reason', 'doc_id', 'source', 'kept_doc_id', 'n_words', 'DOI',
            'PMID', 'Year', 'scopus_doc_type', 'Journal', 'Title', 'Abstract'])
        removed.to_csv(args.log_dir / "removed_records.csv", index=False)
        crosswalk = crosswalk.merge(removed[['doc_id', 'removal_reason', 'kept_doc_id']], on='doc_id', how='left')
        crosswalk['status'] = np.where(crosswalk['doc_id'].isin(df['doc_id']), 'kept', 'removed')
        crosswalk.to_csv(args.output_dir / "crosswalk_00_02_row_to_doc_id.csv", index=False)
        logger.info(f"  Saved crosswalk: {args.output_dir / 'crosswalk_00_02_row_to_doc_id.csv'} "
                    f"({crosswalk['status'].value_counts().to_dict()})")
        pair_df.to_csv(args.log_dir / "duplicate_pairs.csv", index=False)
        text_audit.to_csv(args.log_dir / "text_changes_log.csv", index=False)
        char_log.sort_values('count', ascending=False).to_csv(args.log_dir / "char_mapping_log.csv", index=False)
        pd.concat([eda_before, eda_after], ignore_index=True).to_csv(
            args.log_dir / "eda_source_comparison.csv", index=False)

        flow['removed_total'] = len(removed)
        stats = {
            'record_flow': flow,
            'removed_by_reason': removed.groupby(['removal_reason', 'source']).size()
                                        .unstack(fill_value=0).to_dict(orient='index'),
            'duplicate_pairs_by_rule': pair_df['rule'].value_counts().to_dict() if len(pair_df) else {},
            'text_rules_applied': text_audit[text_audit.rule != '_TOTAL_']
                                  .groupby(['field', 'rule', 'source']).doc_id.nunique()
                                  .unstack(fill_value=0).reset_index().to_dict(orient='records'),
            'warnings': warnings,
            'output_columns': OUTPUT_COLUMNS,
            'parameters': {k: str(v) for k, v in vars(args).items()},
        }
        with open(args.output_dir / "preprocessing_statistics.json", 'w') as f:
            json.dump(stats, f, indent=2, default=str)
        stats['_year_table'] = ytab.to_string()
        write_report(args.log_dir / "eda_report.txt", stats, eda_before, eda_after, args)

        for name in ["00_03_preprocessing.log", "eda_report.txt", "eda_source_comparison.csv",
                     "removed_records.csv", "duplicate_pairs.csv", "text_changes_log.csv",
                     "char_mapping_log.csv"]:
            logger.info(f"  Saved log: {args.log_dir / name}")

        section(logger, "RECORD FLOW")
        for k, v in flow.items():
            logger.info(f"  {k:40s} {v:>8,}")
        section(logger, "STEP 00_03 COMPLETED SUCCESSFULLY")
        return 0

    except Exception as e:
        logger.error(f"ERROR: {e}", exc_info=True)
        logger.error("Step 00_03 FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())
