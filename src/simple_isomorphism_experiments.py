import argparse
import json
import os
from itertools import combinations
import concurrent.futures

import numpy as np

from BREC_experiments import are_graphs_isomorphic_according_to_persistence_diagrams
from datasets.simple_isomorphism_datasets import (
    load_cubic_dataset,
    load_strongly_regular_dataset,
    load_minimal_cayley_dataset,
    get_simple_isomorphism_dataset_names,
)
from ph.diagrams import calculate_persistence_diagram
from ph.filtrations import get_filtration_types, get_filtration_function
from results_extraction import generate_table_isomorphism_experiments
from utils import create_folder_if_not_exists


def get_max_dimensions(dataset_name):
    if dataset_name == "cubic":
        return 2
    elif dataset_name == "strongly_regular":
        return 3
    elif dataset_name == "minimal_cayley":
        return 2
    else:
        raise ValueError(f"Dataset {dataset_name} not recognized")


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
        "-dataset",
        type=str,
        help=f"Name of the dataset. Choose between {', '.join(get_simple_isomorphism_dataset_names())}",
    )
    parser.add_argument(
        "-i",
        "--datasets-dir-root",
        type=str,
        default="../data/simple_isomorphism_datasets",
        help="Directory where the simple isomorphism datasets are located.",
    )
    parser.add_argument(
        "-r",
        "--results-dir-root",
        type=str,
        default="../results/simple_isomorphism_experiments",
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
    parser.add_argument(
        "-t",
        "--table",
        action="store_true",
        help="Generate a table with the results of the experiments. If this flag is set, the filtration, "
        "max-dimension, and datasets-dir arguments will be ignored. Also, the all flag will be ignored",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the results if the file already exists",
    )
    parser.add_argument(
        "--number-of-cpus",
        type=int,
        default=-1,
        help="Number of CPUs to use for the experiments. If -1, all the available CPUs will be used. Only used when "
        "the flag all is set",
    )
    return parser


def perform_all_experiments(
    results_dir_root, dataset_dir_root, overwrite=False, number_of_cpus=-1
):
    if number_of_cpus == -1:
        number_of_cpus = os.cpu_count()
    print(f"Executing tasks in {number_of_cpus} CPUs")
    dataset_names = get_simple_isomorphism_dataset_names()
    filtrations = get_filtration_types()
    futures = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=number_of_cpus) as executor:
        for dataset_name in dataset_names:
            max_dim = get_max_dimensions(dataset_name)
            max_dimensions = list(range(1, max_dim + 1))
            for filtration in filtrations:
                for max_dimension in max_dimensions:
                    print(
                        f"Performing experiment with filtration {filtration} and max-dimension {max_dimension}"
                        f" in dataset {dataset_name}"
                    )
                    futures.append(
                        executor.submit(
                            perform_single_experiment,
                            results_dir_root,
                            dataset_dir_root,
                            dataset_name,
                            filtration,
                            max_dimension,
                            overwrite,
                        )
                    )
        for future in concurrent.futures.as_completed(futures):
            if future.exception() is not None:
                print(f"Exception occurred: {future.exception()}")


def load_isomorphism_dataset(dataset_name: str, dataset_dir_root: str):
    match dataset_name:
        case "cubic":
            return load_cubic_dataset(dataset_dir_root)
        case "strongly_regular":
            return load_strongly_regular_dataset(dataset_dir_root)
        case "minimal_cayley":
            return load_minimal_cayley_dataset(dataset_dir_root)
        case _:
            raise ValueError(f"Dataset {dataset_name} not recognized")


def evaluate_success_rate(subdatasets_ppdd):
    success_rates_subdatasets = dict()
    for name, ppdd in subdatasets_ppdd.items():
        isomorphic_graphs = [
            are_graphs_isomorphic_according_to_persistence_diagrams(ppdd1, ppdd2)
            for ppdd1, ppdd2 in ppdd
        ]
        success_rate = 1 - np.mean(isomorphic_graphs)
        success_rates_subdatasets[name] = success_rate
    return success_rates_subdatasets


def get_subdataset_persistence_diagrams(subdatasets, filtration_fn, k, node_level):
    subdatasets_ppdd = dict()
    for name, graphs in subdatasets.items():
        subdatasets_ppdd[name] = [
            calculate_persistence_diagram(graph, filtration_fn, k, node_level)
            for graph in graphs
        ]
    return subdatasets_ppdd


def obtain_subdataset_pairs(subdatasets_ppdd):
    subdatasets_pairs = dict()
    for name, pd in subdatasets_ppdd.items():
        subdatasets_pairs[name] = list(combinations(pd, 2))
    return subdatasets_pairs


def perform_single_experiment(
    results_dir_root,
    dataset_dir_root,
    dataset_name,
    filtration_name,
    max_dimension,
    overwrite=False,
):
    results_dir = os.path.join(results_dir_root, dataset_name)
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(
        results_dir, f"max_dim_{max_dimension}_filt_{filtration_name}.json"
    )
    if overwrite or not os.path.exists(results_path):
        # Obtain filtration
        filtration_fn, node_level = get_filtration_function(filtration_name)
        # Perform the experiment
        print("Loading the dataset...")
        subdatasets = load_isomorphism_dataset(dataset_name, dataset_dir_root)
        print("Dataset loaded. Computing persistence diagrams for dataset...")
        subdatasets_ppdd = get_subdataset_persistence_diagrams(
            subdatasets, filtration_fn, max_dimension, node_level
        )
        print("Persistence diagrams computed. Obtaining persistence diagrams pairs...")
        subdatasets_pairs = obtain_subdataset_pairs(subdatasets_ppdd)
        print("Persistence diagrams pairs obtained. Performing experiment...")
        # Compute the persistent diagrams
        # Evaluate the success rate
        success_rates_subdatasets = evaluate_success_rate(subdatasets_pairs)
        print("Experiments performed. Saving results...")
        # Save the results in JSON format
        for name, success_rate in success_rates_subdatasets.items():
            results_subdatasets_dir = os.path.join(results_dir, name)
            create_folder_if_not_exists(results_subdatasets_dir)
            results_path_subdataset = os.path.join(
                results_subdatasets_dir,
                f"max_dim_{max_dimension}_filt_{filtration_name}.json",
            )
            with open(results_path_subdataset, "w") as file:
                json.dump(success_rate, file, indent=4)
        print("Done!")


def simple_isomorphism_experiments():
    parser = generate_parser()
    args = parser.parse_args()
    if args.table:
        generate_table_isomorphism_experiments(args.results_dir_root)
    elif args.all:
        perform_all_experiments(
            args.results_dir_root,
            args.datasets_dir_root,
            overwrite=args.overwrite,
            number_of_cpus=args.number_of_cpus,
        )
    else:
        if args.filtration is None or args.max_dimension is None:
            raise ValueError(
                "If the flag all is not set, the filtration and max-dimension arguments must be set"
            )
        perform_single_experiment(
            args.results_dir_root,
            args.datasets_dir_root,
            args.dataset,
            args.filtration,
            args.max_dimension,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    simple_isomorphism_experiments()
