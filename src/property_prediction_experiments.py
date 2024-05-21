import argparse
import concurrent.futures
import json
import os

import numpy as np
from ogb.graphproppred import PygGraphPropPredDataset
from sklearn.ensemble import RandomForestRegressor
from tqdm import tqdm

from classification_tasks import obtain_input_from_graphs
from ph.filtrations import get_filtration_types
from results_extraction import generate_table_property_predictions
from utils import (
    to_networkx_classification_datasets,
    get_max_radius_graph,
    get_girth_graph,
    get_max_diameter_graph,
)

RANDOM_SEED = 42


def get_property_prediction_functions():
    return {
        "radius": run_predict_radius_experiment,
        "girth": run_predict_girth_experiment,
        "diameter": run_predict_diameter_experiment,
    }


def perform_all_property_prediction_experiments(
    results_dir_root, max_dim=2, overwrite=False, number_of_cpus=12
):
    if number_of_cpus == -1:
        number_of_cpus = os.cpu_count()
    print("Downloading dataset if needed...")
    root = "../data/ogb-molhiv"
    PygGraphPropPredDataset(name="ogbg-molhiv", root=root)
    print(f"Executing tasks in {number_of_cpus} CPUs")
    property_names = list(get_property_prediction_functions().keys())
    filtrations = get_filtration_types()
    max_dimensions = list(range(1, max_dim + 1))
    futures = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=number_of_cpus) as executor:
        for filtration in filtrations:
            for max_dimension in max_dimensions:
                for property_name in property_names:
                    if filtration == "vietoris_rips" and max_dimension > 1:
                        continue  # Skip Vietoris-Rips with max-dimension > 1 due to computational constraints
                    print(
                        f"Performing experiment with filtration {filtration} and max-dimension {max_dimension}"
                        f" in property {property_name}"
                    )
                    futures.append(
                        executor.submit(
                            perform_single_property_prediction_experiment,
                            results_dir_root,
                            property_name,
                            filtration,
                            max_dimension,
                            overwrite,
                        )
                    )
        for future in concurrent.futures.as_completed(futures):
            if future.exception() is not None:
                print(f"Exception occurred: {future.exception()}")


def perform_single_property_prediction_experiment(
    results_dir_root, property_name, filtration_name, max_dimension, overwrite=False
):
    results_dir = os.path.join(results_dir_root, property_name)
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(
        results_dir, f"max_dim_{max_dimension}_filt_{filtration_name}.json"
    )
    # We only save the results if the file does not exist or the overwrite flag is set
    if overwrite or not os.path.exists(results_path):
        property_prediction_fn = get_property_prediction_functions()[property_name]
        scores = property_prediction_fn(filtration_name, max_dimension)
        with open(results_path, "w") as f:
            json.dump({"scores": scores.tolist()}, f)


def get_X_y_prediction_experiment(filtration_fn_name, k, property_fn):
    root = "../data/ogb-molhiv"
    dataset = PygGraphPropPredDataset(name="ogbg-molhiv", root=root)
    split_idx = dataset.get_idx_split()
    split_train = set(split_idx["train"].tolist())
    split_valid = set(split_idx["valid"].tolist())
    split_test = set(split_idx["test"].tolist())
    print("Loading graphs...")
    graphs = [to_networkx_classification_datasets(G) for G in tqdm(dataset)]
    print("Computing property...")
    y = [property_fn(G) for G in tqdm(graphs)]
    y = np.array(y)
    y_reg = y.astype(float)
    print(
        f"Graph property computed. Printing label counts for property {property_fn}..."
    )
    print(np.unique(y, return_counts=True))
    graphs_train = [G for i, G in enumerate(graphs) if i in split_train]
    graphs_valid = [G for i, G in enumerate(graphs) if i in split_valid]
    graphs_test = [G for i, G in enumerate(graphs) if i in split_test]
    y_train = np.array([y_reg[i] for i in split_train])
    y_valid = np.array([y_reg[i] for i in split_valid])
    y_test = np.array([y_reg[i] for i in split_test])
    X_train = obtain_input_from_graphs(graphs_train, filtration_fn_name, k)
    X_valid = obtain_input_from_graphs(graphs_valid, filtration_fn_name, k)
    X_test = obtain_input_from_graphs(graphs_test, filtration_fn_name, k)
    number_of_nodes_test = np.array([G.number_of_nodes() for G in graphs_test])

    return X_train, y_train, X_test, y_test, number_of_nodes_test


def run_predict_radius_experiment(filtration_fn_name, k):
    X_train, y_train, X_test, y_test, _ = get_X_y_prediction_experiment(
        filtration_fn_name, k, get_max_radius_graph
    )
    clf = RandomForestRegressor(random_state=RANDOM_SEED)
    clf.fit(X_train, y_train)
    pred_cont = clf.predict(X_test)
    pred = np.round(pred_cont).astype(np.int32)
    accuracy = (y_test == pred).sum() / (float(X_test.shape[0]))
    return np.array([accuracy])


def run_predict_girth_experiment(filtration_fn_name, k):
    X_train, y_train, X_test, y_test, number_of_nodes_test = (
        get_X_y_prediction_experiment(filtration_fn_name, k, get_girth_graph)
    )
    clf = RandomForestRegressor(random_state=RANDOM_SEED)
    clf.fit(X_train, y_train)
    pred_cont = clf.predict(X_test)
    pred = np.round(pred_cont).astype(np.int32)
    pred = np.clip(
        pred, 3, number_of_nodes_test + 1
    )  # Clip the prediction to the number of nodes - 1
    accuracy = (y_test == pred).sum() / (float(X_test.shape[0]))
    return np.array([accuracy])


def run_predict_diameter_experiment(filtration_fn_name, k):
    X_train, y_train, X_test, y_test, _ = get_X_y_prediction_experiment(
        filtration_fn_name, k, get_max_diameter_graph
    )
    clf = RandomForestRegressor(random_state=RANDOM_SEED)
    clf.fit(X_train, y_train)
    pred_cont = clf.predict(X_test)
    pred = np.round(pred_cont).astype(np.int32)
    accuracy = (y_test == pred).sum() / (float(X_test.shape[0]))
    return np.array([accuracy])


def generate_parser():
    parser = argparse.ArgumentParser(description="Run property prediction experiments.")
    parser.add_argument(
        "-t",
        "--table",
        action="store_true",
        help="Generate a table with the results of the experiments. If this flag is set, the filtration, "
        "all other flags will be ignored",
    )
    parser.add_argument(
        "-p",
        "--property",
        type=str,
        help=f"Name of the property to predict. Choose between {', '.join(get_property_prediction_functions().keys())}",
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
        default="../results/task_prediction",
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


def predict_properties_of_graphs():
    parser = generate_parser()
    args = parser.parse_args()
    if args.table:
        print("Generating table")
        generate_table_property_predictions(args.results_dir_root)
    elif args.all:
        perform_all_property_prediction_experiments(
            args.results_dir_root, overwrite=args.overwrite
        )
    else:
        perform_single_property_prediction_experiment(
            args.results_dir_root,
            args.property,
            args.filtration,
            args.max_dimension,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    predict_properties_of_graphs()
