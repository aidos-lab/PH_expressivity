import argparse
import json
import os.path

import numpy as np

from datasets.brec_dataset import BRECDataset
from ph.diagrams import calculate_persistence_diagrams, are_persistence_diagrams_equal
from ph.filtrations import get_filtration_function, get_filtration_types
from results_extraction import generate_table_brec
from utils import create_folder_if_not_exists


def generate_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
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
        "-d",
        "--dataset-dir",
        type=str,
        default="../data/BREC",
        help="Directory where the BREC dataset is located or will be downloaded to",
    )
    parser.add_argument(
        "-r",
        "--results-dir",
        type=str,
        default="../results/BREC",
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
    # Add a flag that allows to generate a table with the results of the experiments
    parser.add_argument(
        "-t",
        "--table",
        action="store_true",
        help="Generate a table with the results of the experiments. If this flag is set, the filtration, "
        "max-dimension, and datasets-dir arguments will be ignored. Also, the all flag will be ignored",
    )
    return parser


def are_graphs_isomorphic_according_to_persistence_diagrams(
    graph1_ppdd: np.ndarray, graph2_ppdd: np.ndarray
) -> bool:
    max_dim_graph1, max_dim_graph2 = int(max(graph1_ppdd[:, 2])), int(
        max(graph2_ppdd[:, 2])
    )
    if max_dim_graph1 != max_dim_graph2:
        raise ValueError(
            "Persistence diagrams must have been computed on the same dimensions"
        )
    isomorphic_graphs = True
    for dim in range(max_dim_graph1):
        pd_1 = graph1_ppdd[graph1_ppdd[:, 2] == dim][:, :2]
        pd_2 = graph2_ppdd[graph2_ppdd[:, 2] == dim][:, :2]
        isomorphic_graphs = are_persistence_diagrams_equal(pd_1, pd_2)
        if not isomorphic_graphs:
            break
    return isomorphic_graphs


def evaluate_on_brec_subsets(persistence_diagrams_pairs: list) -> dict:
    success_rates = dict()
    for name, (start, end) in BRECDataset.GRAPH_TYPES_AND_INDICES.items():
        print(f"Evaluating on subset {name}")
        subset_persistence_diagrams = persistence_diagrams_pairs[start:end]
        # Evaluate the subset
        isomorphic_graphs = [
            are_graphs_isomorphic_according_to_persistence_diagrams(ppdd1, ppdd2)
            for ppdd1, ppdd2 in subset_persistence_diagrams
        ]
        success_rate = 1 - np.mean(isomorphic_graphs)
        success_rates[name] = success_rate
    return success_rates


def perform_brec_experiment(
    filtration_fn: callable,
    node_level: bool,
    max_dimension: int,
    dataset_dir: str,
    results_dir: str,
) -> None:
    brec_dataset = BRECDataset(dataset_dir)
    persistence_diagrams_pairs = [
        calculate_persistence_diagrams(pair, filtration_fn, max_dimension, node_level)
        for pair in brec_dataset
    ]
    success_rates = evaluate_on_brec_subsets(persistence_diagrams_pairs)
    # Save the results in JSON format
    create_folder_if_not_exists(results_dir)
    with open(
        os.path.join(
            results_dir, f"max_dim_{max_dimension}_filt_{filtration_fn.__name__}.json"
        ),
        "w",
    ) as file:
        json.dump(success_rates, file, indent=4)


def perform_all_brec_experiments(dataset_dir: str, results_dir: str, max_dim=4) -> None:
    filtrations = get_filtration_types()
    max_dimensions = list(range(1, max_dim + 1))
    for filtration in filtrations:
        for max_dim in max_dimensions:
            print(
                f"Performing experiment with filtration {filtration} and max-dimension {max_dim}"
            )
            # noinspection PyTypeChecker
            filtration_fn, node_level = get_filtration_function(filtration)
            perform_brec_experiment(
                filtration_fn, node_level, max_dim, dataset_dir, results_dir
            )


def brec_experiments() -> None:
    parser = generate_parser()
    args = parser.parse_args()
    if args.table:
        generate_table_brec(args.results_dir)
    elif args.all:
        perform_all_brec_experiments(args.dataset_dir, args.results_dir)
    else:
        if args.filtration is None or args.max_dimension is None:
            raise ValueError(
                "If the all flag is not set, the filtration and max-dimension arguments must be set"
            )
        filtration_fn, node_level = get_filtration_function(args.filtration)
        perform_brec_experiment(
            filtration_fn,
            node_level,
            args.max_dimension,
            args.dataset_dir,
            args.results_dir,
        )


if __name__ == "__main__":
    brec_experiments()
