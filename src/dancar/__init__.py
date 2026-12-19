"""DANCAR: Disk-ANChor ARrangement & Nested Subspace Arrangement for Directed Graphs.

Modern PyTorch companion package for:
    N. Hata, S. Kaji, A. Yoshida, and K. Fujisawa,
    "Nested Subspace Arrangement for Representation of Relational Data",
    Proceedings of the 37th International Conference on Machine Learning (ICML 2020),
    PMLR 119:4127-4137, 2020.
"""

from __future__ import annotations

from . import cli
from .arrangement import Arrangement, load_arrangement
from .constructive import embed_tree_exact, poincare_distance, poincare_to_dancar
from .datasets import (
    DatasetInfo,
    balanced_tree_graph,
    dataset_path,
    directed_cycle_graph,
    figure10_pair,
    list_datasets,
    load_dataset,
    non_transitive_triplet_graph,
    random_dag,
)
from .graph import DirectedGraph, NodeLabel, load_graph, save_graph
from .metrics import (
    LinkPredictionMetrics,
    ReconstructionMetrics,
    evaluate_link_prediction,
    evaluate_reconstruction,
    radius_outdegree_correlation,
)
from .model import DANCARModel
from .reconstruct import reconstruct_edges
from .trainer import (
    DANCARConfig,
    EpochRecord,
    TrainingResult,
    fit_dancar,
    fit_disk_embedding,
    resolve_device,
)
from .viz import (
    plot_arrangement,
    plot_comparison,
    plot_hub_neighborhoods,
    plot_training_history,
)

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "cli",
    "Arrangement",
    "DANCARConfig",
    "DANCARModel",
    "DatasetInfo",
    "DirectedGraph",
    "EpochRecord",
    "LinkPredictionMetrics",
    "NodeLabel",
    "ReconstructionMetrics",
    "TrainingResult",
    "balanced_tree_graph",
    "dataset_path",
    "directed_cycle_graph",
    "embed_tree_exact",
    "evaluate_link_prediction",
    "evaluate_reconstruction",
    "figure10_pair",
    "fit_dancar",
    "fit_disk_embedding",
    "list_datasets",
    "load_arrangement",
    "load_dataset",
    "load_graph",
    "non_transitive_triplet_graph",
    "plot_arrangement",
    "plot_comparison",
    "plot_hub_neighborhoods",
    "plot_training_history",
    "poincare_distance",
    "poincare_to_dancar",
    "radius_outdegree_correlation",
    "random_dag",
    "reconstruct_edges",
    "resolve_device",
    "save_graph",
]
