#!/usr/bin/env python3
"""
Figures of the harmonized corpus (step 00_03 output, 44,826 records).

Generates:
1. Publication timeline (papers per year)            -> Figure 2 of the manuscript
2. Abstract length distribution (word count)         -> Supplementary Figure S2

Inputs:
    - merged_harmonized.csv (step 00_03 output)

Outputs:
    - fig_publication_timeline.png
    - fig_abstract_length.png
    - corpus_statistics.csv, publications_per_year.csv (data behind the figures)

Author: Reda Zahri
Date: 2025
"""

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.gridspec import GridSpec


# ============================================================
# LOGGING CONFIGURATION
# ============================================================

def configure_logging(log_file: Path = None) -> logging.Logger:
    """Configure logging with file and console output."""
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=handlers,
        force=True
    )
    return logging.getLogger(__name__)


# ============================================================
# DATA PROCESSING FUNCTIONS
# ============================================================

def parse_year(year_value) -> int:
    """
    Parse year from various formats.
    
    PubMed: integer year (e.g., 2020)
    Scopus: date string (e.g., "15.06.2020" or "dd.mm.yyyy")
    
    Args:
        year_value: Year value in any format
        
    Returns:
        Integer year or None if parsing fails
    """
    if pd.isna(year_value):
        return None
    
    # If already an integer
    if isinstance(year_value, (int, np.integer)):
        return int(year_value)
    
    # If string, try to extract year
    year_str = str(year_value).strip()
    
    # Try direct integer conversion
    try:
        year = int(float(year_str))
        if 1900 <= year <= 2030:
            return year
    except (ValueError, OverflowError):
        pass
    
    # Try to extract from date format (dd.mm.yyyy)
    date_pattern = r'(\d{1,2})\.(\d{1,2})\.(\d{4})'
    match = re.search(date_pattern, year_str)
    if match:
        year = int(match.group(3))
        if 1900 <= year <= 2030:
            return year
    
    # Try to find any 4-digit year in the string
    year_pattern = r'\b(19|20)\d{2}\b'
    match = re.search(year_pattern, year_str)
    if match:
        year = int(match.group(0))
        if 1900 <= year <= 2030:
            return year
    
    return None


def extract_database_source(df: pd.DataFrame, logger: logging.Logger) -> pd.Series:
    """
    Identify whether each record comes from PubMed or Scopus.
    
    First checks if 'source' column exists (which directly indicates PubMed/Scopus).
    Otherwise uses heuristics based on ID columns.
    
    Args:
        df: Input DataFrame
        logger: Logger instance
        
    Returns:
        Series with database source labels
    """
    logger.info("Identifying database sources...")
    
    # Check if 'source' column exists (lowercase)
    if 'source' in df.columns:
        logger.info("Using 'source' column for database identification")
        source = df['source'].fillna('Unknown').astype(str)
        
        # Standardize values
        source = source.str.strip()
        source = source.replace({'pubmed': 'PubMed', 'PUBMED': 'PubMed', 'scopus': 'Scopus', 'SCOPUS': 'Scopus'})
        
        pubmed_count = (source == 'PubMed').sum()
        scopus_count = (source == 'Scopus').sum()
        unknown_count = (~source.isin(['PubMed', 'Scopus'])).sum()
        
        logger.info(f"PubMed records: {pubmed_count:,}")
        logger.info(f"Scopus records: {scopus_count:,}")
        if unknown_count > 0:
            logger.warning(f"Unknown source records: {unknown_count:,}")
        
        return source
    
    # Also check for 'Source' with capital S
    if 'Source' in df.columns:
        logger.info("Using 'Source' column for database identification")
        source = df['Source'].fillna('Unknown').astype(str)
        
        # Standardize values
        source = source.str.strip()
        source = source.replace({'pubmed': 'PubMed', 'PUBMED': 'PubMed', 'scopus': 'Scopus', 'SCOPUS': 'Scopus'})
        
        pubmed_count = (source == 'PubMed').sum()
        scopus_count = (source == 'Scopus').sum()
        unknown_count = (~source.isin(['PubMed', 'Scopus'])).sum()
        
        logger.info(f"PubMed records: {pubmed_count:,}")
        logger.info(f"Scopus records: {scopus_count:,}")
        if unknown_count > 0:
            logger.warning(f"Unknown source records: {unknown_count:,}")
        
        return source
    
    # Fallback to ID-based detection
    logger.info("'source' column not found, using ID-based heuristics")
    source = pd.Series(['Unknown'] * len(df), index=df.index)
    
    # Check for PubMed identifiers
    pmid_cols = [col for col in df.columns if 'PMID' in col.upper() or col.upper() == 'PUBMED_ID']
    if pmid_cols:
        pmid_col = pmid_cols[0]
        source[df[pmid_col].notna()] = 'PubMed'
        logger.info(f"Identified {(source == 'PubMed').sum():,} PubMed records via {pmid_col}")
    
    # Check for Scopus identifiers
    scopus_cols = [col for col in df.columns if 'SCOPUS' in col.upper() or col.upper() in ['EID', 'SCOPUS_ID']]
    if scopus_cols:
        scopus_col = scopus_cols[0]
        source[(df[scopus_col].notna()) & (source == 'Unknown')] = 'Scopus'
        logger.info(f"Identified {(source == 'Scopus').sum():,} Scopus records via {scopus_col}")
    
    # Log unknown sources
    unknown_count = (source == 'Unknown').sum()
    if unknown_count > 0:
        logger.warning(f"{unknown_count:,} records with unknown database source")
    
    return source


def calculate_abstract_statistics(df: pd.DataFrame, text_column: str, logger: logging.Logger) -> Tuple[pd.Series, dict]:
    """
    Calculate word count and character count statistics for abstracts.
    
    Args:
        df: Input DataFrame
        text_column: Name of abstract text column
        logger: Logger instance
        
    Returns:
        Tuple of (word_counts Series, statistics dict)
    """
    logger.info(f"Calculating abstract statistics from column '{text_column}'...")
    
    abstracts = df[text_column].fillna('').astype(str)
    
    # Calculate word counts
    word_counts = abstracts.apply(lambda x: len(x.split()))
    char_counts = abstracts.apply(len)
    
    stats = {
        'n_abstracts': len(abstracts),
        'n_empty': (word_counts == 0).sum(),
        'word_count_min': int(word_counts[word_counts > 0].min()) if (word_counts > 0).any() else 0,
        'word_count_max': int(word_counts.max()),
        'word_count_mean': float(word_counts.mean()),
        'word_count_median': float(word_counts.median()),
        'word_count_std': float(word_counts.std()),
        'char_count_mean': float(char_counts.mean()),
        'char_count_median': float(char_counts.median()),
    }
    
    logger.info(f"Abstract statistics: mean={stats['word_count_mean']:.1f} words, "
                f"median={stats['word_count_median']:.1f} words")
    
    return word_counts, stats


# ============================================================
# VISUALIZATION FUNCTIONS
# ============================================================

def create_publication_timeline(df: pd.DataFrame, year_col: str, output_dir: Path, logger: logging.Logger):
    """
    Create publication timeline showing papers per year.
    
    Args:
        df: Input DataFrame with parsed year column
        year_col: Name of year column
        output_dir: Output directory
        logger: Logger instance
    """
    logger.info("Creating publication timeline...")
    
    # Count papers per year
    year_counts = df[year_col].value_counts().sort_index()
    
    # Remove outliers (too old or future years)
    current_year = float(2025)
    year_counts = year_counts[(year_counts.index >= 1990) & (year_counts.index <= current_year)]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Bar plot
    bars = ax.bar(year_counts.index, year_counts.values, 
                   color='steelblue', edgecolor='black', linewidth=0.5, alpha=0.8)
    
    # Add trend line
    z = np.polyfit(year_counts.index, year_counts.values, 2)
    p = np.poly1d(z)
    ax.plot(year_counts.index, p(year_counts.index), 
            'r--', linewidth=2, alpha=0.7, label='Trend (polynomial)')
    
    # Formatting
    ax.set_xlabel('Publication Year', fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of Publications', fontsize=12, fontweight='bold')
    ax.set_title('Publication Timeline: Dairy Cattle Epidemiology Literature Corpus',
                 fontsize=14, fontweight='bold', pad=20)
    
    # Add statistics annotation (top right)
    total_papers = year_counts.sum()
    year_range = f"{year_counts.index.min()}-{year_counts.index.max()}"
    peak_year = year_counts.idxmax()
    peak_count = year_counts.max()
    
    stats_text = (
        f"Total papers: {total_papers:,}\n"
        f"Year range: {year_range}\n"
        f"Peak year: {peak_year} ({peak_count:,} papers)"
    )
    
    ax.text(0.90, 0.98, stats_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9, edgecolor='black', linewidth=1))
    
    # Legend (upper left) - FIXED: removed conflicting bbox_to_anchor
    legend_elements = [
        mpatches.Patch(facecolor='steelblue', edgecolor='black', linewidth=0.5,
                      label=f'Yearly publications count (2000-2025)'),
        plt.Line2D([0], [0], color='red', linestyle='--', linewidth=2, label='Trend')
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=9, framealpha=0.95,
              edgecolor='black', fancybox=True, shadow=True)
    
    # Grid
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    
    # Save
    for ext in ['png']:
        output_path = output_dir / f'fig_publication_timeline.{ext}'
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved: {output_path}")
    
    plt.close(fig)


def create_abstract_length_distribution(word_counts: pd.Series, output_dir: Path, logger: logging.Logger):
    """
    Create visualization showing distribution of abstract lengths.
    
    Args:
        word_counts: Series of word counts per abstract
        output_dir: Output directory
        logger: Logger instance
    """
    logger.info("Creating abstract length distribution plot...")
    
    # Filter out empty abstracts
    valid_counts = word_counts[word_counts > 0]
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Histogram
    ax1.hist(valid_counts, bins=50, color='skyblue', edgecolor='black', linewidth=0.5, alpha=0.8)
    
    # Add statistics lines
    mean_val = valid_counts.mean()
    median_val = valid_counts.median()
    
    ax1.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.0f}')
    ax1.axvline(median_val, color='green', linestyle='--', linewidth=2, label=f'Median: {median_val:.0f}')
    
    ax1.set_xlabel('Abstract Length (words)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax1.set_title('Distribution of Abstract Lengths', fontsize=13, fontweight='bold', pad=20)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_axisbelow(True)
    
    # Box plot
    bp = ax2.boxplot(valid_counts, vert=True, patch_artist=True,
                     widths=0.5,
                     boxprops=dict(facecolor='lightblue', edgecolor='black', linewidth=1.5),
                     medianprops=dict(color='red', linewidth=2),
                     whiskerprops=dict(color='black', linewidth=1.5),
                     capprops=dict(color='black', linewidth=1.5))
    
    ax2.set_ylabel('Abstract Length (words)', fontsize=12, fontweight='bold')
    ax2.set_title('Abstract Length Statistics', fontsize=13, fontweight='bold', pad=20)
    ax2.set_xticklabels(['All Abstracts'])
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.set_axisbelow(True)
    
    # Add statistics annotation
    stats_text = (
        f"Min: {valid_counts.min():.0f}\n"
        f"Q1: {valid_counts.quantile(0.25):.0f}\n"
        f"Median: {median_val:.0f}\n"
        f"Q3: {valid_counts.quantile(0.75):.0f}\n"
        f"Max: {valid_counts.max():.0f}\n"
        f"Mean: {mean_val:.0f}\n"
        f"Std: {valid_counts.std():.0f}"
    )
    
    ax2.text(1.15, 0.5, stats_text, transform=ax2.transAxes,
            fontsize=9, verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.suptitle('Abstract Length Analysis', fontsize=15, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    # Save
    for ext in ['png']:
        output_path = output_dir / f'fig_abstract_length.{ext}'
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved: {output_path}")
    
    plt.close(fig)


def save_statistics_csv(df: pd.DataFrame, year_col: str, source_col: str, 
                        abstract_stats: dict, output_dir: Path, logger: logging.Logger):
    """
    Save detailed corpus statistics to CSV.
    
    Args:
        df: Input DataFrame
        year_col: Name of year column
        source_col: Name of source column
        abstract_stats: Dictionary of abstract statistics
        output_dir: Output directory
        logger: Logger instance
    """
    logger.info("Saving corpus statistics to CSV...")
    
    # Compile statistics
    source_counts = df[source_col].value_counts()
    year_counts = df[year_col].value_counts().sort_index()
    
    stats_dict = {
        'total_documents': len(df),
        'year_min': int(df[year_col].min()),
        'year_max': int(df[year_col].max()),
        'year_range': f"{int(df[year_col].min())}-{int(df[year_col].max())}",
        'pubmed_count': int(source_counts.get('PubMed', 0)),
        'scopus_count': int(source_counts.get('Scopus', 0)),
        'unknown_source_count': int(source_counts.get('Unknown', 0)),
        'pubmed_percentage': float(source_counts.get('PubMed', 0) / len(df) * 100),
        'scopus_percentage': float(source_counts.get('Scopus', 0) / len(df) * 100),
        'peak_year': int(year_counts.idxmax()),
        'peak_year_count': int(year_counts.max()),
        **abstract_stats
    }
    
    # Convert to DataFrame
    stats_df = pd.DataFrame([stats_dict])
    
    # Save
    output_path = output_dir / 'corpus_statistics.csv'
    stats_df.to_csv(output_path, index=False)
    logger.info(f"Saved: {output_path}")
    
    # Also save detailed year counts
    year_df = pd.DataFrame({
        'year': year_counts.index,
        'count': year_counts.values
    })
    output_path = output_dir / 'publications_per_year.csv'
    year_df.to_csv(output_path, index=False)
    logger.info(f"Saved: {output_path}")


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description="Visualize corpus statistics and overview",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
    python visualization/corpus_statistics.py \\
        --input generated_data/00_03_harmonization_qc/merged_harmonized.csv \\
        --output-dir generated_data/visualization/corpus_statistics \\
        --text-column Abstract \\
        --year-column Year
        """
    )
    
    parser.add_argument(
        '--input',
        type=Path,
        required=True,
        help='Input CSV file (step 00_03: merged_harmonized.csv)'
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        required=True,
        help='Output directory for visualizations'
    )
    parser.add_argument(
        '--text-column',
        type=str,
        default='Abstract',
        help='Column name containing abstract text (default: Abstract)'
    )
    parser.add_argument(
        '--year-column',
        type=str,
        default='Year',
        help='Column name containing year data (default: Year)'
    )
    parser.add_argument(
        '--top-journals',
        type=int,
        default=20,
        help='Number of top journals to display (default: 20)'
    )
    
    args = parser.parse_args()
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Configure logging
    logger = configure_logging(args.output_dir / "corpus_statistics.log")
    
    # Log header
    logger.info("=" * 70)
    logger.info("VISUALIZATION: CORPUS STATISTICS")
    logger.info("=" * 70)
    logger.info(f"Input:         {args.input}")
    logger.info(f"Output dir:    {args.output_dir}")
    logger.info(f"Text column:   {args.text_column}")
    logger.info(f"Year column:   {args.year_column}")
    logger.info("=" * 70)
    logger.info("")
    
    try:
        # Validate input
        if not args.input.exists():
            raise FileNotFoundError(f"Input file not found: {args.input}")
        
        # Load data
        logger.info("Loading corpus data...")
        df = pd.read_csv(args.input)
        logger.info(f"Loaded {len(df):,} documents with {len(df.columns)} columns")
        logger.info("")
        
        # Check required columns
        if args.text_column not in df.columns:
            raise ValueError(f"Text column '{args.text_column}' not found in CSV")
        if args.year_column not in df.columns:
            raise ValueError(f"Year column '{args.year_column}' not found in CSV")
        
        # Parse years
        logger.info("Parsing publication years...")
        df['year_parsed'] = df[args.year_column].apply(parse_year)
        valid_years = df['year_parsed'].notna().sum()
        logger.info(f"Successfully parsed {valid_years:,} years ({valid_years/len(df)*100:.1f}%)")
        logger.info("")
        
        # Extract database sources
        df['database_source'] = extract_database_source(df, logger)
        logger.info("")
        
        # Calculate abstract statistics
        word_counts, abstract_stats = calculate_abstract_statistics(df, args.text_column, logger)
        logger.info("")
        
        # Create visualizations
        create_publication_timeline(df, 'year_parsed', args.output_dir, logger)
        logger.info("")
        
        create_abstract_length_distribution(word_counts, args.output_dir, logger)
        logger.info("")
        
        # Save statistics
        save_statistics_csv(df, 'year_parsed', 'database_source', 
                           abstract_stats, args.output_dir, logger)
        logger.info("")
        
        # Log completion
        logger.info("=" * 70)
        logger.info("VISUALIZATION COMPLETED SUCCESSFULLY")
        logger.info("=" * 70)
        logger.info("Output files:")
        logger.info(f"  - {args.output_dir}/fig_publication_timeline.png")
        logger.info(f"  - {args.output_dir}/fig_abstract_length.png")
        logger.info(f"  - {args.output_dir}/corpus_statistics.csv")
        logger.info(f"  - {args.output_dir}/publications_per_year.csv")
        logger.info(f"  - {args.output_dir}/corpus_statistics.log")
        logger.info("=" * 70)
        
        return 0
        
    except Exception as e:
        logger.error(f"ERROR: {e}", exc_info=True)
        logger.error("Visualization FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())