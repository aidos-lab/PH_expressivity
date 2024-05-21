"""Testing predictive capabilities."""

import argparse
import logging
import warnings

import gudhi as gd

import networkx as nx
import numpy as np
import pandas as pd

from python_log_indenter import IndentedLoggerAdapter

from gtda.diagrams import BettiCurve

from sklearn.linear_model import RidgeCV

from ph.filtrations import ollivier_ricci_curvature
from utils import propagate_edge_attribute_to_nodes, propagate_node_attribute_to_edges


def calculate_persistent_homology(G, k=3):
    """Calculate persistent homology of graph clique complex."""
    st = gd.SimplexTree()

    for v, w in G.nodes(data=True):
        weight = w["curvature"]
        st.insert([v], filtration=weight)

    for u, v, w in G.edges(data=True):
        weight = w["curvature"]
        st.insert([u, v], filtration=weight)

    st.make_filtration_non_decreasing()
    st.expansion(k)
    persistence_pairs = st.persistence(persistence_dim_max=True)

    diagrams = []

    for dimension in range(k + 1):
        diagram = [(c, d) for dim, (c, d) in persistence_pairs if dim == dimension]

        diagrams.append(diagram)

    return diagrams


def degrees(G):
    """Calculate degrees vector."""
    return [deg for _, deg in nx.degree(G)]


def laplacian_eigenvalues(G):
    """Calculate Laplacian and return eigenvalues."""
    with warnings.catch_warnings():
        warnings.simplefilter(action="ignore", category=FutureWarning)
        return nx.laplacian_spectrum(G)


def prob_rw(G, node, node_to_index):
    """Probability measure based on random walk probabilities."""
    import scipy as sp

    A = nx.to_scipy_sparse_array(G, format="csr").todense()
    n, m = A.shape
    D = sp.sparse.csr_array(
        sp.sparse.spdiags(A.sum(axis=1), 0, m, n, format="csr")
    ).todense()

    P = np.linalg.inv(D) @ A

    values = np.zeros(len(G.nodes))
    values[node_to_index[node]] = 1.0

    x = values
    values = x + P @ x + P @ P @ x

    values /= values.sum()
    return values


def prob_two_hop(G, node, node_to_index):
    """Probability measure based on two-hop neighbourhoods."""
    alpha = 0.5
    values = np.zeros(len(G.nodes))
    values[node_to_index[node]] = alpha

    subgraph = nx.ego_graph(G, node, radius=2)

    w = 0.25

    direct_neighbors = list(G.neighbors(node))
    for neighbor in direct_neighbors:
        values[node_to_index[neighbor]] = (1 - alpha) * w

    w = 0.05

    for neighbor in subgraph.nodes():
        if neighbor not in direct_neighbors and neighbor != node:
            index = node_to_index[neighbor]
            values[index] = (1 - alpha) * w

    values /= values.sum()
    return values


def run_experiment(graphs, curvature_fn, prob_fn, k, node_level=False):
    """Run experiment on all graphs for a given probability function."""
    for graph in graphs:
        if prob_fn is not None:
            curvature = curvature_fn(graph, prob_fn=prob_fn)
        else:
            curvature = curvature_fn(graph)

        # Assign node-level attribute
        if node_level:
            curvature = {v: c for v, c in zip(graph.nodes(), curvature)}
            nx.set_node_attributes(graph, curvature, "curvature")

        # Assign edge-based attribute. This is the normal assignment
        # procedure whenever we are dealing with proper curvature
        # measurements.
        else:
            curvature = {e: c for e, c in zip(graph.edges(), curvature)}
            nx.set_edge_attributes(graph, curvature, "curvature")

    persistence_diagrams = []
    X = []

    for graph in graphs:
        if node_level:
            propagate_node_attribute_to_edges(graph, "curvature")
        else:
            propagate_edge_attribute_to_nodes(
                graph, "curvature", pooling_fn=lambda x: -1
            )

        diagrams = calculate_persistent_homology(graph, k=k)

        triples = []

        max_destruction = -1

        for dim, diagram in enumerate(diagrams):
            for x, y in diagram:
                max_destruction = max(max_destruction, x)
                if np.isfinite(y):
                    max_destruction = max(max_destruction, y)

        for dim, diagram in enumerate(diagrams):
            for x, y in diagram:
                if np.isfinite(y):
                    triples.append((x, y, dim))
                else:
                    triples.append((x, max_destruction, dim))

        triples = np.asarray(triples)
        features = BettiCurve(n_bins=10).fit_transform([triples])
        X.append(features.ravel())

    X = np.asarray(X)
    y = []

    for graph in graphs:
        diam = 0
        lengths = dict(nx.all_pairs_shortest_path_length(graph))
        for source in lengths:
            diam = max(diam, np.max(list(lengths[source].values())))

        y.append(diam)

    # for graph in graphs:
    #    diam = 0
    #    girth = min(len(cycle) for cycle in nx.cycle_basis(graph))

    #    print(girth)

    #    y.append(diam)

    clf = RidgeCV(scoring="neg_mean_absolute_error")
    clf.fit(X, y)
    e1 = clf.best_score_

    print([f"{pred - true:.2f}" for pred, true in zip(clf.predict(X), y)])

    clf = RidgeCV(scoring="r2")
    clf.fit(X, y)
    e2 = clf.best_score_

    return e1, e2


if __name__ == "__main__":
    N = 100
    n = 100
    c = 10.0
    p = c / n

    print(p)

    seeds = np.random.default_rng(42).integers(4096, 8192, size=N)
    print(seeds)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        help="If set, store output in specified file.",
    )

    parser.add_argument(
        "-k",
        type=int,
        default=2,
        help="Specifies maximum expansion dimension for graphs.",
    )

    args = parser.parse_args()
    graphs = [
        nx.watts_strogatz_graph(n, 5, p, seed=int(s)) for i, s in zip(range(N), seeds)
    ]

    prob_fns = [
        ("default", None),
        # ("random_walk", prob_rw),
        # ("two_hop", prob_two_hop),
    ]

    # Will collect rows for the output of the experimental table later
    # on. This makes it possible to "fire and forget" some jobs on the
    # cluster.
    rows = []

    logging.basicConfig(format="%(message)s", level=logging.INFO)
    log = IndentedLoggerAdapter(logging.getLogger(__name__))

    log.info(f"Running experiment with {len(graphs)} graphs")

    log.info("Laplacian spectrum")
    log.add()

    e1, e2 = run_experiment(
        graphs, laplacian_eigenvalues, None, args.k, node_level=True
    )

    rows.append(
        {
            "name": "Laplacian spectrum",
            "raw": [e1],
            "tda": [e2],
        },
    )

    log.sub()

    log.info("Degrees")
    log.add()

    e1, e2 = run_experiment(graphs, degrees, None, args.k, node_level=True)

    rows.append(
        {
            "name": "Degrees",
            "raw": [e1],
            "tda": [e2],
        },
    )

    log.sub()

    log.sub()
    log.info("Ollivier--Ricci curvature")

    log.add()

    for name, prob_fn in prob_fns:
        log.add()
        log.info(f"Probability measure: {name}")

        e1, e2 = run_experiment(graphs, ollivier_ricci_curvature, prob_fn, args.k)

        rows.append(
            {
                "name": "Ollivier--Ricci curvature",
                "prob": name,
                "raw": [e1],
                "tda": [e2],
            },
        )

        log.sub()

    log.sub()

    rows = [pd.DataFrame.from_dict(row) for row in rows]
    df = pd.concat(rows, ignore_index=True)
    print(df)

    if args.output is not None:
        df.to_csv(args.output, index=False)
