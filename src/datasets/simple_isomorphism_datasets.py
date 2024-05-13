import os.path

import networkx as nx
from itertools import combinations


def load_cubic_dataset(dataset_dir_root):
    dataset_path = os.path.join(dataset_dir_root, "cubic")
    return load_subdatasets(dataset_path)


def load_strongly_regular_dataset(dataset_dir_root):
    dataset_path = os.path.join(dataset_dir_root, "SR")
    return load_subdatasets(dataset_path)


def load_minimal_cayley_dataset(dataset_dir_root):
    def get_corrected_name(subdataset_name):
        return "cay" + subdataset_name[15:].split("Vertices")[0]

    dataset_path = os.path.join(dataset_dir_root, "cay")
    subdatasets = load_subdatasets(dataset_path)
    # Change name
    subdatasets = {
        get_corrected_name(name): graphs for name, graphs in subdatasets.items()
    }
    return subdatasets


def load_subdatasets(dataset_path: str):
    subdataset_names = [f for f in os.listdir(dataset_path) if f.endswith(".g6")]
    subdatasets = {
        name[:-3]: nx.read_graph6(os.path.join(dataset_path, name))
        for name in subdataset_names
    }
    return subdatasets


def obtain_graph_pairs(subdatasets):
    subdatasets_pairs = dict()
    for name, graphs in subdatasets.items():
        subdatasets_pairs[name] = list(combinations(graphs, 2))
    return subdatasets_pairs
