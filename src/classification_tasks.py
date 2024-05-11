import argparse
import json
import os.path

import networkx as nx
import numpy as np
from ogb.graphproppred import PygGraphPropPredDataset, Evaluator
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from torch_geometric.datasets import TUDataset

from ph.diagrams import calculate_persistence_diagrams
from ph.filtrations import get_filtration_function, get_filtration_types
from results_extraction import generate_table_classification
from utils import pad_diagrams, to_networkx_classification_datasets

from gtda.diagrams import PersistenceImage

RANDOM_SEED = 42


def get_map_dataset_to_classification_functions():
    return {
        "MUTAG": run_tu_dataset_classification,
        "IMDB-BINARY": run_tu_dataset_classification,
        "PROTEINS": run_tu_dataset_classification,
        "NCI1": run_tu_dataset_classification,
        "ogb-molhiv": run_molhiv_dataset_classification,
    }


def obtain_input_from_graphs(graphs: list[nx.Graph], filtration_fn_name, k):
    filtration_fn, node_level = get_filtration_function(filtration_fn_name)
    persistence_diagrams = calculate_persistence_diagrams(
        graphs, filtration_fn, k, node_level=node_level
    )
    all_diagrams = pad_diagrams(persistence_diagrams)
    all_diagrams = np.stack(all_diagrams)
    # Remove infinities by associating the maximum value of creation and destruction.
    # This is a not a canonical way to handle infinities, and must be taken into account
    # for other applications.
    max_creation = np.max(np.ma.masked_invalid(all_diagrams)[:, :, 0])
    max_destruction = np.max(np.ma.masked_invalid(all_diagrams)[:, :, 1])
    all_diagrams[np.isinf(all_diagrams)] = max(max_creation, max_destruction)
    # Get topological vectorizations of persistence diagrams.
    featuriser = PersistenceImage(n_bins=10)
    X = featuriser.fit_transform(all_diagrams)
    X = X.reshape(X.shape[0], -1)
    return X


def run_classification_general(
    graphs: list[nx.Graph], y: np.ndarray, filtration_fn_name, k
):
    X = obtain_input_from_graphs(graphs, filtration_fn_name, k)
    # Perform classification.
    cv = StratifiedKFold(shuffle=True, n_splits=3, random_state=RANDOM_SEED)
    scores = []
    for train_index, test_index in cv.split(X, y):
        X_train, y_train = X[train_index], y[train_index]
        X_test, y_test = X[test_index], y[test_index]
        clf = RandomForestClassifier(random_state=RANDOM_SEED)
        clf.fit(X_train, y_train)
        score = clf.score(X_test, y_test)
        scores.append(score)
    scores = np.array(scores)
    return scores


def run_tu_dataset_classification(dataset_name: str, filtration_fn_name, k):
    root = "../../data/TUDataset"
    dataset = TUDataset(
        root,
        name=dataset_name,
        cleaned=True,
        use_edge_attr=False,
        use_node_attr=False,
    )
    graphs = [to_networkx_classification_datasets(G) for G in dataset]
    y = np.concatenate([G.graph["y"].numpy() for G in graphs])
    return run_classification_general(graphs, y, filtration_fn_name, k)


def run_molhiv_dataset_classification(dataset_name: str, filtration_fn_name, k):
    root = "../../data/ogb-molhiv"
    ogb_dataset = dataset = PygGraphPropPredDataset(name="ogbg-molhiv", root=root)
    split_idx = dataset.get_idx_split()
    split_train = set(split_idx["train"].tolist())
    split_valid = set(split_idx["valid"].tolist())
    split_test = set(split_idx["test"].tolist())
    graphs = [to_networkx_classification_datasets(G) for G in dataset]
    y = np.concatenate([G.graph["y"].numpy() for G in graphs])
    graphs_train = [G for i, G in enumerate(graphs) if i in split_train]
    graphs_valid = [G for i, G in enumerate(graphs) if i in split_valid]
    graphs_test = [G for i, G in enumerate(graphs) if i in split_test]
    y_train = np.array([y[i] for i in split_train])
    y_valid = np.array([y[i] for i in split_valid])
    y_test = np.array([y[i] for i in split_test])
    X_train = obtain_input_from_graphs(graphs_train, filtration_fn_name, k)
    X_valid = obtain_input_from_graphs(graphs_valid, filtration_fn_name, k)
    X_test = obtain_input_from_graphs(graphs_test, filtration_fn_name, k)
    # Perform classification.
    clf = RandomForestClassifier(random_state=RANDOM_SEED)
    clf.fit(X_train, y_train)
    # Test the classifier.
    evaluator = Evaluator(name="ogbg-molhiv")
    y_pred = clf.predict(X_test).reshape(-1, 1)
    input_dict = {"y_true": y_test, "y_pred": y_pred}
    result = evaluator.eval(input_dict)["rocauc"]
    return np.array([result])


def generate_parser():
    parser = argparse.ArgumentParser(description="Run classification experiments.")
    # Add a flag that allows to generate a table with the results of the experiments
    parser.add_argument(
        "-t",
        "--table",
        action="store_true",
        help="Generate a table with the results of the experiments. If this flag is set, the filtration, "
             "max-dimension, and datasets-dir arguments will be ignored. Also, the all flag will be ignored",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="MUTAG",
        help="Name of the dataset to use for classification.",
    )
    parser.add_argument(
        "-f",
        "--filtration",
        choices=get_filtration_types(),
        help=f"Filtration to use for the BREC dataset. Choose between {', '.join(get_filtration_types())}",
    )
    parser.add_argument(
        "-k",
        "--max-dimension",
        type=int,
        help="Maximum dimension for persistent homology",
    )
    parser.add_argument(
        "-r",
        "--results-dir-root",
        type=str,
        default="../results/classification",
        help="Directory where the results of the experiment will be stored",
    )
    # Add a flag all to perform the experiments on all the available filtrations and dimensions
    parser.add_argument(
        "-a",
        "--all",
        action="store_true",
        help="Perform the experiments on all the available filtrations and dimensions. If this flag is set, the "
        "filtration and max-dimension arguments will be ignored",
    )
    # Add a flag overwrite to overwrite the results if the file already exists
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the results if the file already exists",
    )
    return parser


def perform_all_experiments(results_dir_root, max_dim=2, overwrite=False):
    dataset_names = list(get_map_dataset_to_classification_functions().keys())
    filtrations = get_filtration_types()
    max_dimensions = list(range(1, max_dim + 1))
    for filtration in filtrations:
        for max_dimension in max_dimensions:
            for dataset_name in dataset_names:
                print(
                    f"Performing experiment with filtration {filtration} and max-dimension {max_dim}"
                    f" in dataset {dataset_name}"
                )
                perform_single_experiment(
                    results_dir_root,
                    dataset_name,
                    filtration,
                    max_dimension,
                    overwrite=overwrite,
                )


def perform_single_experiment(
    results_dir_root, dataset_name, filtration_name, max_dimension, overwrite=False
):
    results_dir = os.path.join(results_dir_root, dataset_name)
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(
        results_dir, f"max_dim_{max_dimension}_filt_{filtration_name}.json"
    )
    # We only save the results if the file does not exist or the overwrite flag is set
    if overwrite or not os.path.exists(results_path):
        classification_fn = get_map_dataset_to_classification_functions()[dataset_name]
        scores = classification_fn(dataset_name, filtration_name, max_dimension)
        with open(results_path, "w") as f:
            json.dump({"scores": scores.tolist()}, f)


def classification_experiments() -> None:
    parser = generate_parser()
    args = parser.parse_args()
    if args.table:
        print("Generating table")
        generate_table_classification(args.results_dir_root)
        print("Table generated")
    elif args.all:
        perform_all_experiments(args.results_dir_root, overwrite=args.overwrite)
    else:
        if args.filtration is None or args.max_dimension is None:
            raise ValueError(
                "If the flag all is not set, the filtration and max-dimension arguments must be set"
            )
        perform_single_experiment(
            args.results_dir_root,
            args.dataset,
            args.filtration,
            args.max_dimension,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    classification_experiments()
