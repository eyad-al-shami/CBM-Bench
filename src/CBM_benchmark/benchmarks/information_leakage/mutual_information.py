"""Mutual-information estimators required by the CTL metric."""

import numpy as np
from scipy.special import digamma
from sklearn.metrics.cluster import mutual_info_score
from sklearn.neighbors import KDTree, NearestNeighbors


def estimate_discrete_mutual_information(
    values: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Estimate mutual information between two discrete one-dimensional arrays."""
    values = np.asarray(values).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    if values.shape != labels.shape:
        raise ValueError("values and labels must contain the same number of samples.")
    return float(mutual_info_score(values, labels))


def estimate_continuous_discrete_mutual_information(
    values: np.ndarray,
    labels: np.ndarray,
    n_neighbors: int,
) -> float:
    """Estimate mutual information between continuous values and discrete labels.

    This is the nearest-neighbor estimator used by the original CTL
    implementation.
    """
    values = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels).reshape(-1)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2:
        raise ValueError("values must have shape [N] or [N, D].")
    if values.shape[0] != labels.shape[0]:
        raise ValueError("values and labels must contain the same number of samples.")
    if n_neighbors < 1:
        raise ValueError("n_neighbors must be at least 1.")

    num_samples = values.shape[0]
    radius = np.empty(num_samples)
    label_counts = np.empty(num_samples)
    neighbors_per_sample = np.empty(num_samples)
    nearest_neighbors = NearestNeighbors()

    for label in np.unique(labels):
        label_mask = labels == label
        label_count = int(label_mask.sum())
        if label_count > 1:
            neighbors = min(n_neighbors, label_count - 1)
            nearest_neighbors.set_params(n_neighbors=neighbors)
            nearest_neighbors.fit(values[label_mask])
            distances = nearest_neighbors.kneighbors()[0]
            radius[label_mask] = np.nextafter(distances[:, -1], 0)
            neighbors_per_sample[label_mask] = neighbors
        label_counts[label_mask] = label_count

    usable = label_counts > 1
    if not np.any(usable):
        raise ValueError("Every task label occurs only once; CTL cannot be estimated.")

    values = values[usable]
    radius = radius[usable]
    label_counts = label_counts[usable]
    neighbors_per_sample = neighbors_per_sample[usable]
    num_usable_samples = values.shape[0]

    tree = KDTree(values)
    points_within_radius = tree.query_radius(
        values,
        radius,
        count_only=True,
        return_distance=False,
    )
    points_within_radius = np.asarray(points_within_radius)

    mutual_information = (
        digamma(num_usable_samples)
        + np.mean(digamma(neighbors_per_sample))
        - np.mean(digamma(label_counts))
        - np.mean(digamma(points_within_radius))
    )
    return max(0.0, float(mutual_information))


def estimate_concept_label_mutual_information(
    concepts: np.ndarray,
    labels: np.ndarray,
    concept_output_type: str,
    n_neighbors: int,
) -> np.ndarray:
    """Estimate mutual information with the task label for every concept.

    Binary concepts use discrete mutual information. Probability concepts use
    the continuous-discrete nearest-neighbor estimator with the same small
    random perturbation as the original implementation.
    """
    concepts = np.asarray(concepts)
    labels = np.asarray(labels).reshape(-1)
    if concepts.ndim != 2:
        raise ValueError("concepts must have shape [N, K].")
    if concepts.shape[0] != labels.shape[0]:
        raise ValueError("concepts and labels must contain the same samples.")
    if concept_output_type not in {"binary", "probability"}:
        raise ValueError("concept_output_type must be 'binary' or 'probability'.")

    estimates = np.zeros(concepts.shape[1], dtype=np.float64)
    for concept_index in range(concepts.shape[1]):
        concept_values = concepts[:, concept_index]
        if concept_output_type == "binary":
            estimates[concept_index] = estimate_discrete_mutual_information(
                concept_values,
                labels,
            )
        else:
            noise = (
                1e-10
                * np.mean(concept_values)
                * np.random.randn(*concept_values.shape)
            )
            estimates[concept_index] = (
                estimate_continuous_discrete_mutual_information(
                    concept_values + noise,
                    labels,
                    n_neighbors,
                )
            )
    return estimates
