import argparse
import os
import warnings

import gudhi as gd
import networkx as nx
import numpy as np

from torch_geometric.datasets import TUDataset

from nammu.curvature import ollivier_ricci_curvature

from nammu.utils import propagate_edge_attribute_to_nodes
from nammu.utils import propagate_node_attribute_to_edges

from nammu.evalutation_experiments.utils import to_networkx_tudataset

from gtda.diagrams import Amplitude
from gtda.diagrams import BettiCurve
from gtda.diagrams import PersistenceImage

from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier


def degrees(G):
    """Calculate degrees vector."""
    return [deg for _, deg in nx.degree(G)]


def laplacian_eigenvalues(G):
    """Calculate Laplacian and return eigenvalues."""
    with warnings.catch_warnings():
        warnings.simplefilter(action="ignore", category=FutureWarning)
        return nx.laplacian_spectrum(G)


def calculate_persistent_homology(G, k=3):
    """Calculate persistent homology of graph clique complex."""
    st = gd.SimplexTree()

    for v, w in G.nodes(data=True):
        weight = w["filtration"]
        st.insert([v], filtration=weight)

    for u, v, w in G.edges(data=True):
        weight = w["filtration"]
        st.insert([u, v], filtration=weight)

    st.make_filtration_non_decreasing()
    st.expansion(k)
    persistence_pairs = st.persistence(persistence_dim_max=True)

    diagrams = []

    for dimension in range(k + 1):
        diagram = [
            (c, d, dimension)
            for dim, (c, d) in persistence_pairs
            if dim == dimension
        ]

        if len(diagram) == 0:
            diagram = [(0, 0, dimension)]

        diagrams.append(diagram)

    return diagrams


def calculate_persistence_diagrams(graphs, filtration_fn, k, node_level=False):
    for graph in graphs:
        filtration_values = filtration_fn(graph)

        # Assign node-level attribute
        if node_level:
            filtration_values = {
                v: c for v, c in zip(graph.nodes(), filtration_values)
            }
            nx.set_node_attributes(graph, filtration_values, "filtration")

        # Assign edge-based attribute. This is the assignment procedure
        # for when we are dealing with curvature filtrations.
        else:
            filtration_values = {
                e: c for e, c in zip(graph.edges(), filtration_values)
            }
            nx.set_edge_attributes(graph, filtration_values, "filtration")

    persistence_diagrams = []

    for graph in graphs:
        if node_level:
            propagate_node_attribute_to_edges(graph, "filtration")
        else:
            propagate_edge_attribute_to_nodes(
                graph, "filtration", pooling_fn=lambda x: -1
            )

        diagrams = calculate_persistent_homology(graph, k=k)
        diagrams = np.vstack(diagrams)

        persistence_diagrams.append(diagrams)

    return persistence_diagrams


def pad_diagrams(diagrams):
    """Pad persistence diagrams to be of the same length."""
    D = np.vstack(diagrams)

    min_d = int(np.min(D[:, 2]))
    max_d = int(np.max(D[:, 2]))

    max_features_per_dim = {}

    for diagram in diagrams:
        for dim in range(min_d, max_d + 1):
            n_features = np.sum(diagram[:, 2] == dim)

            max_features_per_dim[dim] = max(
                n_features, max_features_per_dim.get(dim, 2)
            )

    for dim, max_features in max_features_per_dim.items():
        for index, diagram in enumerate(diagrams):
            n_features = np.sum(diagram[:, 2] == dim)

            offset = max_features - n_features
            padding = np.zeros((offset, 3))

            # Ensure that values are being padded with the right
            # dimension.
            padding[:, 2] = dim

            # Somewhat inelegant: we just replace the stored diagram
            # with a padded one.
            diagrams[index] = np.vstack((diagram, padding))

    return diagrams


def run_classification(
    dataset_name, filtration_fn, filtration_fn_name, k, node_level=False
):
    root = os.path.dirname(os.path.realpath(__file__))
    root = os.path.join(root, "../data/TU")

    dataset = TUDataset(
        root,
        name=dataset_name,
        cleaned=True,
        use_edge_attr=False,
        use_node_attr=False,
    )
    graphs = [to_networkx_tudataset(G) for G in dataset]

    persistence_diagrams = calculate_persistence_diagrams(
        graphs, filtration_fn, k, node_level=node_level
    )

    all_diagrams = pad_diagrams(persistence_diagrams)
    all_diagrams = np.stack(all_diagrams)

    max_creation = np.max(np.ma.masked_invalid(all_diagrams)[:, :, 0])
    max_destruction = np.max(np.ma.masked_invalid(all_diagrams)[:, :, 1])
    all_diagrams[np.isinf(all_diagrams)] = max(max_creation, max_destruction)

    featuriser = PersistenceImage(n_bins=10)
    X = featuriser.fit_transform(all_diagrams)
    X = X.reshape(len(X), -1)
    y = np.asarray([G["y"].numpy()[0] for G in dataset])

    cv = StratifiedKFold(shuffle=True, n_splits=3, random_state=42)
    scores = []
    for train_index, test_index in cv.split(X, y):
        X_train, y_train = X[train_index], y[train_index]
        X_test, y_test = X[test_index], y[test_index]

        clf = RandomForestClassifier(random_state=42)
        clf.fit(X_train, y_train)
        score = clf.score(X_test, y_test)
        scores.append(score)

    print(
        filtration_fn_name,
        f"({k}):",
        f"{100.0*np.mean(scores):.2f}±{100.0*np.std(scores):.2f}",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("DATASET", type=str)
    parser.add_argument("-k", "--max-dimension", type=int, default=1)

    args = parser.parse_args()
    name = args.DATASET
    k = args.max_dimension

    run_classification(name, ollivier_ricci_curvature, "C", k)
    run_classification(name, degrees, "D", k, node_level=True)
    run_classification(name, laplacian_eigenvalues, "L", k, node_level=True)
