import argparse
import json
import os.path

import numpy as np

from datasets.BRECDataset import BRECDataset
from ph.diagrams import calculate_persistence_diagrams, are_persistence_diagrams_equal
from ph.filtrations import get_filtration_function, get_filtration_types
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


def generate_table(results_dir: str) -> None:
    """
    Generates a LaTeX booktabs table with the results of the experiments. The table has a first column representing
    the subdataset of BREC in which the success rate was computed.
    The following columns represent the different filtrations. D is used as a name for the degree filtration, C for the
    curvature filtration, and L for the Laplacian filtration. The table is saved in the results directory.
    Each filtration column is repeated as many times as dimensions were used in the experiments. Each cell in the table
    contains the success rate of the experiment in the corresponding subdataset, filtration, and dimension. We assume
    that a continuous range of dimensions was used in the experiments.
    :param results_dir: The directory where the results of the experiments are stored.
    """

    filtration_names = {
        "D": "degrees",
        "O": "ollivier_ricci_curvature",
        "F": "forman_curvature",
        "L": "laplacian_eigenvalues",
        "V": "vietoris_rips",
    }
    filtration_keys = list(filtration_names.keys())

    def get_success_rates_for_experiment(
        dim: int, subdataset: str, filtration: str
    ) -> float | str:
        filename = f"max_dim_{dim}_filt_{filtration_names[filtration]}.json"
        if not os.path.exists(os.path.join(results_dir, filename)):
            return "-"
        with open(os.path.join(results_dir, filename), "r") as file:
            rates = json.load(file)
        return rates[subdataset]

    def format_bold(value, max_value):
        if value == "-":
            return value
        return f"\\textbf{{{value:.3f}}}" if value == max_value else f"{value:.3f}"

    if not os.path.exists(results_dir):
        raise ValueError(
            "The results directory does not exist. Have the experiments been performed?"
        )
    experiments_filenames = list(
        filter(lambda x: x.endswith(".json"), os.listdir(results_dir))
    )
    experiments_dimensions = set(
        [int(filename.split("_")[2]) for filename in experiments_filenames]
    )
    minimum_dimension, maximum_dimension = min(experiments_dimensions), max(
        experiments_dimensions
    )
    # Get the names of the subdatasets
    subdatasets = list(BRECDataset.GRAPH_TYPES_AND_INDICES.keys())
    # Remove the 'Reliability' key, as this is not considered in the results of the BREC paper experiments and
    # it is used for other purposes
    subdatasets.remove("Reliability")
    filtrations = list(filtration_names.keys())
    # Determine the number of columns for multicolumn based on dimensions
    num_columns = (maximum_dimension - minimum_dimension + 1) * len(filtrations)

    # Begin the LaTeX table construction
    table_latex = "\\begin{tabular}{l" + " c" * num_columns + " }\n"
    table_latex += "\\toprule\n"

    # First header row with 'Data' label and 'k = x' labels spanning len(filtration_keys) columns each
    table_latex += "\\multirow{" + str(len(filtration_keys)) + "}{*}{Data} "
    for dim in range(minimum_dimension, maximum_dimension + 1):
        table_latex += (
            " & \\multicolumn{"
            + str(len(filtration_keys))
            + "}{c}{$k = "
            + str(dim)
            + "$}"
        )
    table_latex += " \\\\\n"

    # Second header row with 'Filtration' multicolumn and a midrule underneath
    table_latex += "\\cmidrule(lr){" + str(2) + "-" + str(num_columns + 1) + "}\n"
    table_latex += " & \\multicolumn{" + str(num_columns) + "}{c}{Filtration} \\\\\n"
    table_latex += "\\cmidrule(lr){" + str(2) + "-" + str(num_columns + 1) + "}\n"

    # Third header row with filtration methods.
    table_latex += (
        " & "
        + " & ".join(filtration_keys * (maximum_dimension - minimum_dimension + 1))
        + " \\\\\n"
    )

    table_latex += "\\midrule\n"
    all_success_rates = []
    # Add the content of the table
    subdatasets_examples = []
    for subdataset in subdatasets:
        subdataset_range = BRECDataset.GRAPH_TYPES_AND_INDICES[subdataset]
        subdatasets_examples.append(subdataset_range[1] - subdataset_range[0])
        row = [subdataset.replace("_", "\_") + f" ({subdatasets_examples[-1]})"]
        total_success_rates = []
        for dim in range(minimum_dimension, maximum_dimension + 1):
            success_rates = [
                get_success_rates_for_experiment(dim, subdataset, filtration)
                for filtration in filtrations
            ]
            total_success_rates.extend(success_rates)
        max_value = max(
            [rate for rate in total_success_rates if rate != "-"]
        )  # Discard non-computed rates
        # Format the rates, highlight the max
        formatted_rates = [format_bold(rate, max_value) for rate in total_success_rates]
        row.extend(formatted_rates)
        table_latex += " & ".join(row) + " \\\\\n"
        all_success_rates.append(
            [rate if rate != "-" else -1.0 for rate in total_success_rates]
        )
    # Add the averages for each column as a new rowç
    total_number_of_graphs = (
        BRECDataset.GRAPH_TYPES_AND_INDICES[subdatasets[-1]][1]
        - BRECDataset.GRAPH_TYPES_AND_INDICES[subdatasets[0]][0]
    )
    avg_row = [f"Average ({total_number_of_graphs})"]
    # Compute the average success rates
    all_success_rates = np.array(all_success_rates)
    # Average by column
    subdatasets_examples = np.array(subdatasets_examples)
    avg_success_rates = np.average(
        all_success_rates, axis=0, weights=subdatasets_examples
    )
    max_value = max(avg_success_rates)
    # Now, as experiments with average = -1.0 are the ones that were not computed, we will replace them with '-'
    avg_success_rates = [
        rate if not np.isclose(rate, -1.0) else "-" for rate in avg_success_rates
    ]
    # Format the rates, highlight the max
    formatted_avg_rates = [format_bold(rate, max_value) for rate in avg_success_rates]
    avg_row.extend(formatted_avg_rates)
    table_latex += "\\cmidrule(lr){" + str(2) + "-" + str(num_columns + 1) + "}\n"
    table_latex += " & ".join(avg_row) + " \\\\\n"
    # End table
    table_latex += "\\bottomrule\n"
    table_latex += "\\end{tabular}"

    # Save or print your table
    with open(os.path.join(results_dir, "results_table.tex"), "w") as file:
        file.write(table_latex)

    print("Table has been generated and saved to results_table.tex")


def brec_experiments() -> None:
    parser = generate_parser()
    args = parser.parse_args()
    if args.table:
        generate_table(args.results_dir)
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
