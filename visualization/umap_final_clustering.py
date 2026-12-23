#!/usr/bin/env python3
"""
Visualization: UMAP Clustering

Creates publication-quality UMAP visualizations showing the embedding space
and topic clustering results.

Generates:
1. UMAP scatter plot - Initial clustering (all topics)
2. UMAP scatter plot - Final clustering (after filtering)
3. Side-by-side comparison (before/after)
4. UMAP with topic labels overlay

Inputs:
    - embeddings.npy (Step 03)
    - document_info.csv (Step 05)
    - topic_info.csv (Step 05)
    - embeddings_rerun.npy (Step 08)
    - document_info_rerun.csv (Step 09)
    - topic_info_rerun.csv (Step 09)

Outputs:
    - fig_umap_initial.png/pdf
    - fig_umap_final.png/pdf
    - fig_umap_comparison.png/pdf
    - fig_umap_with_labels.png/pdf

Author: Reda Zahri
Date: 2025
"""

import argparse
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.manifold import TSNE
import umap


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
# UMAP REDUCTION
# ============================================================

def compute_umap_2d(embeddings: np.ndarray, logger: logging.Logger, 
                    random_state: int = 42) -> np.ndarray:
    """
    Compute UMAP 2D reduction of embeddings.
    
    Args:
        embeddings: Input embeddings (n_samples, n_features)
        logger: Logger instance
        random_state: Random seed
        
    Returns:
        2D UMAP coordinates (n_samples, 2)
    """
    logger.info(f"Computing UMAP 2D reduction for {len(embeddings):,} embeddings...")
    
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        metric='cosine',
        random_state=random_state,
        verbose=False
    )
    
    umap_2d = reducer.fit_transform(embeddings)
    logger.info(f"UMAP reduction complete: {umap_2d.shape}")
    
    return umap_2d


# ============================================================
# VISUALIZATION FUNCTIONS
# ============================================================

def create_umap_with_labels(umap_coords: np.ndarray, topics: np.ndarray,
                           topic_info: pd.DataFrame, output_dir: Path, 
                           logger: logging.Logger, n_labels: int = 20):
    """
    Create UMAP plot with topic labels overlay (top N topics).
    """
    logger.info(f"Creating UMAP with labels (top {n_labels} topics)")
    
    fig, ax = plt.subplots(figsize=(16, 12))
    
    # Get topic sizes
    topic_counts = pd.Series(topics[topics != -1]).value_counts()
    top_topics = topic_counts.head(n_labels).index.tolist()
    
    logger.info(f"Top {n_labels} topics: {top_topics}")
    
    # Separate outliers, top topics, and other topics
    outlier_mask = topics == -1
    top_topic_mask = np.isin(topics, top_topics)
    other_mask = ~(outlier_mask | top_topic_mask)
    
    # Plot outliers (WHITE with BLACK outline)
    if outlier_mask.sum() > 0:
        ax.scatter(umap_coords[outlier_mask, 0],
                  umap_coords[outlier_mask, 1],
                  c='white', s=20, alpha=0.8,
                  edgecolors='black', linewidths=0.5,
                  label=f'Outliers (n={outlier_mask.sum():,})',
                  zorder=1)
    
    # Plot other topics (SOLID GRAY, no outline)
    if other_mask.sum() > 0:
        ax.scatter(umap_coords[other_mask, 0],
                  umap_coords[other_mask, 1],
                  c='#bdbdbd', s=25, alpha=0.6,
                  edgecolors='none',
                  label=f'Other topics (n={other_mask.sum():,})',
                  zorder=2)
    
    # Color palette for top topics
    colors = plt.cm.tab20(np.linspace(0, 1, 20))
    
    # Plot and label top topics
    for i, topic_id in enumerate(top_topics):
        topic_mask = topics == topic_id
        points = umap_coords[topic_mask]
        
        # Plot points
        ax.scatter(points[:, 0], points[:, 1],
                  c=[colors[i % 20]], s=50, alpha=0.8,
                  edgecolors='black', linewidths=0.5,
                  label=f'Topic {topic_id}',
                  zorder=3)
        
        # Calculate centroid for label
        centroid_x = points[:, 0].mean()
        centroid_y = points[:, 1].mean()
        
        # Get topic label (use representation words if available)
        if 'Representation' in topic_info.columns:
            topic_row = topic_info[topic_info['Topic'] == topic_id]
            if not topic_row.empty:
                # Get representation and parse it safely
                rep_data = topic_row.iloc[0]['Representation']
                
                # Handle different representation formats
                if isinstance(rep_data, str):
                    # Try to parse string representation
                    try:
                        rep = eval(rep_data)
                    except:
                        rep = None
                else:
                    rep = rep_data
                
                # Extract words safely
                if rep and isinstance(rep, (list, tuple)):
                    words = []
                    for item in rep[:3]:
                        if isinstance(item, (list, tuple)) and len(item) >= 1:
                            words.append(item[0])  # Get word from (word, score) tuple
                        elif isinstance(item, str):
                            words.append(item)  # Already a string
                    label_text = ', '.join(words) if words else f'Topic {topic_id}'
                else:
                    label_text = f'Topic {topic_id}'
            else:
                label_text = f'Topic {topic_id}'
        else:
            label_text = f'Topic {topic_id}'
        
        # Add label with background
        ax.text(centroid_x, centroid_y, label_text,
               fontsize=9, fontweight='bold',
               ha='center', va='center',
               bbox=dict(boxstyle='round,pad=0.5', 
                        facecolor='white',
                        edgecolor=colors[i % 20],
                        linewidth=2,
                        alpha=0.95),
               zorder=100)
    
    # Formatting
    ax.set_xlabel('UMAP Dimension 1', fontsize=12, fontweight='bold')
    ax.set_ylabel('UMAP Dimension 2', fontsize=12, fontweight='bold')
    ax.set_title(f'UMAP Clustering with Topic Labels\nTop {n_labels} Largest Topics Highlighted',
                fontsize=14, fontweight='bold', pad=20)
    
    # Legend - show all labeled topics in a single column
    handles, labels = ax.get_legend_handles_labels()
    
    # Organize legend entries
    # First 2: Outliers and Other topics
    # Next N: All labeled topics
    if len(handles) > 2:
        # Always use single column for better readability
        n_legend_items = len(handles)
        
        ax.legend(handles, labels,
                 loc='center left', bbox_to_anchor=(1, 0.5),
                 frameon=True, fontsize=8, ncol=1,
                 title=f'Legend ({n_legend_items} items)',
                 title_fontsize=9)
    else:
        ax.legend(handles, labels,
                 loc='center left', bbox_to_anchor=(1, 0.5),
                 frameon=True, fontsize=9, ncol=1)
    
    # Grid
    ax.grid(True, alpha=0.2)
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    
    # Save
    for ext in ['png']:
        output_path = output_dir / f'fig_umap_with_labels.{ext}'
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved: {output_path}")
    
    plt.close(fig)


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description="Figure 4: 2D UMAP projection of the final (Phase 2B) clustering after QC",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--embeddings-final', type=Path, required=True,
                       help='Phase 2B embeddings of the fitted corpus (Step 08: embeddings_rerun.npy)')
    parser.add_argument('--doc-info-final', type=Path, required=True,
                       help='Phase 2B document info after QC (Step 11: 09_train_rerun/document_info_rerun.csv)')
    parser.add_argument('--topic-info-final', type=Path, required=True,
                       help='Phase 2B topic info after QC (Step 11: 09_train_rerun/topic_info_rerun.csv)')
    parser.add_argument('--output-dir', type=Path, required=True,
                       help='Output directory')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for UMAP (default: 42)')
    parser.add_argument('--n-labels', type=int, default=15,
                       help='Number of topic labels to show (default: 15)')

    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(args.output_dir / "umap_final_clustering.log")

    logger.info("=" * 70)
    logger.info("FIGURE 4: UMAP PROJECTION OF THE FINAL CLUSTERING (AFTER QC)")
    logger.info("=" * 70)
    logger.info(f"Output dir: {args.output_dir}")
    logger.info(f"Random seed: {args.seed}")
    logger.info("=" * 70)
    logger.info("")

    try:
        # Step 08 embeddings are aligned with the fitted Phase 2B corpus (9,570 documents). Step 11 keeps
        # the documents that pass the quality control (9,180) and records their row in the fitted corpus
        # (row_fitted): the embeddings of the documents kept are selected with that column.
        logger.info("Loading final clustering data...")
        embeddings_fitted = np.load(args.embeddings_final)
        doc_info_final = pd.read_csv(args.doc_info_final)
        topic_info_final = pd.read_csv(args.topic_info_final)
        rows = doc_info_final['row_fitted'].to_numpy()
        if rows.min() < 0 or rows.max() >= len(embeddings_fitted) or len(np.unique(rows)) != len(rows):
            raise ValueError("row_fitted does not index the step-08 embeddings one-to-one")
        embeddings_final = embeddings_fitted[rows]
        logger.info(f"Final: {len(embeddings_final):,} of {len(embeddings_fitted):,} embeddings kept after QC, "
                    f"{len(doc_info_final['Topic'].unique())} unique topics")
        logger.info("")

        umap_final = compute_umap_2d(embeddings_final, logger, args.seed)
        logger.info("")

        create_umap_with_labels(
            umap_final,
            doc_info_final['Topic'].values,
            topic_info_final,
            args.output_dir,
            logger,
            n_labels=args.n_labels
        )
        logger.info("")

        logger.info("=" * 70)
        logger.info("VISUALIZATION COMPLETED SUCCESSFULLY")
        logger.info("=" * 70)
        logger.info(f"  - {args.output_dir}/fig_umap_with_labels.png")
        logger.info(f"  - {args.output_dir}/umap_final_clustering.log")
        logger.info("=" * 70)
        return 0

    except Exception as e:
        logger.error(f"ERROR: {e}", exc_info=True)
        logger.error("Visualization FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())