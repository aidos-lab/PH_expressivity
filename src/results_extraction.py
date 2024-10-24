import json
import os

import numpy as np

from datasets.brec_dataset import BRECDataset
from datasets.simple_isomorphism_datasets import get_simple_isomorphism_dataset_names

filtration_names = {
    "D": "degree",
    "O": "ollivier_ricci_curvature",
    "F": "forman_ricci_curvature",
    "L": "laplacian",
    "V": "vietoris_rips",
    "A": "alpha_complex",
}


def get_head_table(minimum_dimension, maximum_dimension, filtration_keys, num_columns):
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
    return table_latex


def get_tail_table():
    table_latex = "\\bottomrule\n"
    table_latex += "\\end{tabular}"
    return table_latex


def generate_table_brec(results_dir: str) -> None:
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
    # Determine the number of columns for multicolumn based on dimensions
    num_columns = (maximum_dimension - minimum_dimension + 1) * len(filtration_keys)

    # Begin the LaTeX table construction
    table_latex = get_head_table(
        minimum_dimension, maximum_dimension, filtration_keys, num_columns
    )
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
                for filtration in filtration_keys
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
    table_latex += get_tail_table()

    # Save table
    with open(os.path.join(results_dir, "results_table.tex"), "w") as file:
        file.write(table_latex)

    print("Table has been generated and saved to results_table.tex")


def format_scores_classification(total_scores: list) -> list:
    max_value = max([avg for avg, _ in total_scores if avg != "-"])
    formatted_scores = []
    for avg, std in total_scores:
        if avg == "-":
            formatted_scores.append("-")
        else:
            formatted_scores.append(
                f"$\\mathbf{{{avg:.2f} \\pm {std:.2f}}}$"
                if np.isclose(avg, max_value)
                else f"${avg:.2f} \\pm {std:.2f}$"
            )
    return formatted_scores


def format_scores_prediction(total_scores: list) -> list:
    max_value = max([score for score in total_scores if score != "-"])
    formatted_scores = []
    for score in total_scores:
        if score == "-":
            formatted_scores.append("-")
        else:
            formatted_scores.append(
                f"$\\mathbf{{{score:.2f}}}$"
                if np.isclose(score, max_value)
                else f"${score:.2f}$"
            )
    return formatted_scores


def generate_table_classification(results_dir: str):
    filtration_keys = list(filtration_names.keys())

    def get_avg_std_scores(dim: int, dataset: str, filtration: str) -> tuple:
        filename = f"max_dim_{dim}_filt_{filtration_names[filtration]}.json"
        if not os.path.exists(os.path.join(results_dir, dataset, filename)):
            return "-", "-"
        with open(os.path.join(results_dir, dataset, filename), "r") as file:
            scores = np.array(json.load(file)["scores"])
            avg = np.mean(scores)
            std = np.std(scores)
        return avg, std

    dataset_names = list(
        filter(
            lambda x: os.path.isdir(os.path.join(results_dir, x)),
            os.listdir(results_dir),
        )
    )
    experiments_dimensions = set(
        [
            int(filename.split("_")[2])
            for dataset_name in dataset_names
            for filename in os.listdir(os.path.join(results_dir, dataset_name))
            if filename.endswith(".json")
        ]
    )
    minimum_dimension, maximum_dimension = min(experiments_dimensions), max(
        experiments_dimensions
    )
    # Determine the number of columns for multicolumn based on dimensions
    num_columns = (maximum_dimension - minimum_dimension + 1) * len(filtration_keys)
    # Begin the LaTeX table construction
    table_latex = get_head_table(
        minimum_dimension, maximum_dimension, filtration_keys, num_columns
    )
    for dataset in dataset_names:
        row = ["\\texttt{" + dataset.replace("_", "\_") + "}"]
        total_scores = []
        for dim in range(minimum_dimension, maximum_dimension + 1):
            avg_std_scores = [
                get_avg_std_scores(dim, dataset, filtration)
                for filtration in filtration_keys
            ]
            total_scores.extend(avg_std_scores)
        # Format the scores
        formatted_scores = format_scores_classification(total_scores)
        row.extend(formatted_scores)
        table_latex += " & ".join(row) + " \\\\\n"
    # End table
    table_latex += get_tail_table()
    # Save table
    with open(os.path.join(results_dir, "results_table.tex"), "w") as file:
        file.write(table_latex)

    print("Table has been generated and saved to results_table.tex")


def generate_table_for_specific_simple_graph_dataset(
    results_dir: str, dataset_name: str
):
    results_dir = os.path.join(results_dir, dataset_name)

    def get_success_rate(dim, subdataset_name, filtration):
        filename = f"max_dim_{dim}_filt_{filtration_names[filtration]}.json"
        if not os.path.exists(os.path.join(results_dir, subdataset_name, filename)):
            return "-"
        with open(os.path.join(results_dir, subdataset_name, filename), "r") as file:
            success_rate = np.array(json.load(file))
        return float(success_rate)

    def format_success_rates(total_success_rates: list):
        max_value = max([sr for sr in total_success_rates if sr != "-"])
        formatted_success_rates = []
        for success_rate in total_success_rates:
            if success_rate == "-":
                formatted_success_rates.append("-")
            else:
                formatted_success_rates.append(
                    f"$\\mathbf{{{success_rate:.2f}}}$"
                    if np.isclose(success_rate, max_value)
                    else f"${success_rate:.2f}$"
                )
        return formatted_success_rates

    filtration_keys = list(filtration_names.keys())
    subdataset_names = list(
        filter(
            lambda x: os.path.isdir(os.path.join(results_dir, x)),
            os.listdir(results_dir),
        )
    )
    # Order the names by lexicographic order
    subdataset_names = sorted(subdataset_names)
    experiments_dimensions = set(
        [
            int(filename.split("_")[2])
            for subdataset_name in subdataset_names
            for filename in os.listdir(os.path.join(results_dir, subdataset_name))
            if filename.endswith(".json")
        ]
    )
    minimum_dimension, maximum_dimension = min(experiments_dimensions), max(
        experiments_dimensions
    )
    # Determine the number of columns for multicolumn based on dimensions
    num_columns = (maximum_dimension - minimum_dimension + 1) * len(filtration_keys)
    # Begin the LaTeX table construction
    table_latex = get_head_table(
        minimum_dimension, maximum_dimension, filtration_keys, num_columns
    )
    for subdataset_name in subdataset_names:
        row = [f"\\texttt{{{subdataset_name}}}"]
        total_success_rates = []
        for dim in range(minimum_dimension, maximum_dimension + 1):
            success_rates = [
                get_success_rate(dim, subdataset_name, filtration)
                for filtration in filtration_keys
            ]
            total_success_rates.extend(success_rates)
        # Format the rates
        formatted_success_rates = format_success_rates(total_success_rates)
        row.extend(formatted_success_rates)
        table_latex += " & ".join(row) + " \\\\\n"
    # End table
    table_latex += get_tail_table()
    # Save table
    with open(os.path.join(results_dir, "results_table.tex"), "w") as file:
        file.write(table_latex)
    print("Table has been generated and saved to results_table.tex")


def generate_table_isomorphism_experiments(results_dir: str):
    dataset_names = get_simple_isomorphism_dataset_names()
    for name in dataset_names:
        generate_table_for_specific_simple_graph_dataset(results_dir, name)


def generate_table_property_predictions(results_dir: str):
    filtration_keys = list(filtration_names.keys())

    def get_score(dim: int, property: str, filtration: str) -> float | str:
        filename = f"max_dim_{dim}_filt_{filtration_names[filtration]}.json"
        if not os.path.exists(os.path.join(results_dir, property, filename)):
            return "-"
        with open(os.path.join(results_dir, property, filename), "r") as file:
            score = json.load(file)["scores"][0]
        return score

    properties_names = list(
        filter(
            lambda x: os.path.isdir(os.path.join(results_dir, x)),
            os.listdir(results_dir),
        )
    )

    experiments_dimensions = set(
        [
            int(filename.split("_")[2])
            for dataset_name in properties_names
            for filename in os.listdir(os.path.join(results_dir, dataset_name))
            if filename.endswith(".json")
        ]
    )

    minimum_dimension, maximum_dimension = min(experiments_dimensions), max(
        experiments_dimensions
    )
    # Determine the number of columns for multicolumn based on dimensions
    num_columns = (maximum_dimension - minimum_dimension + 1) * len(filtration_keys)
    # Begin the LaTeX table construction
    table_latex = get_head_table(
        minimum_dimension, maximum_dimension, filtration_keys, num_columns
    )
    for property in properties_names:
        row = ["\\texttt{" + property.replace("_", "\_") + "}"]
        total_scores = []
        for dim in range(minimum_dimension, maximum_dimension + 1):
            scores = [
                get_score(dim, property, filtration) for filtration in filtration_keys
            ]
            total_scores.extend(scores)
        # Format the scores
        formatted_scores = format_scores_prediction(total_scores)
        row.extend(formatted_scores)
        table_latex += " & ".join(row) + " \\\\\n"
    # End table
    table_latex += get_tail_table()
    # Save table
    with open(os.path.join(results_dir, "results_table.tex"), "w") as file:
        file.write(table_latex)
