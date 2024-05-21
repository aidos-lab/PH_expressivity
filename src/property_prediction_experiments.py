import argparse
import json
import os

import numpy as np
from ogb.graphproppred import PygGraphPropPredDataset
from sklearn.ensemble import RandomForestRegressor
from tqdm import tqdm

from classification_tasks import obtain_input_from_graphs
from ph.filtrations import get_filtration_types
from results_extraction import generate_table_property_predictions
from utils import to_networkx_classification_datasets, get_max_radius_graph

RANDOM_SEED = 42


def get_property_prediction_functions():
    return {"radius": run_predict_radius_experiment}


def perform_all_property_prediction_experiments(
    results_dir_root, max_dim=2, overwrite=False
):
    property_names = list(get_property_prediction_functions().keys())
    filtrations = get_filtration_types()
    max_dimensions = list(range(1, max_dim + 1))
    for filtration in filtrations:
        for max_dimension in max_dimensions:
            for property_name in property_names:
                print(
                    f"Performing experiment with filtration {filtration} and max-dimension {max_dimension}"
                    f" in property {property_name}"
                )
                perform_single_property_prediction_experiment(
                    results_dir_root,
                    property_name,
                    filtration,
                    max_dimension,
                    overwrite=overwrite,
                )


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


def run_predict_radius_experiment(filtration_fn_name, k):
    root = "../data/ogb-molhiv"
    dataset = PygGraphPropPredDataset(name="ogbg-molhiv", root=root)
    split_idx = dataset.get_idx_split()
    split_train = set(split_idx["train"].tolist())
    split_valid = set(split_idx["valid"].tolist())
    split_test = set(split_idx["test"].tolist())
    print("Loading graphs...")
    graphs = [to_networkx_classification_datasets(G) for G in tqdm(dataset)]
    print("Computing radius...")
    y = [get_max_radius_graph(G) for G in tqdm(graphs)]
    y = np.array(y)
    y_reg = y.astype(float)
    print("Radius computed. Printing label counts...")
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
