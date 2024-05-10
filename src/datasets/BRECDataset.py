import os

import numpy as np
from torch.utils.data.dataset import Dataset

from utils import create_folder_if_not_exists, download_file


class BRECDataset(Dataset):
    GRAPH_TYPES_AND_INDICES = {
        "Basic": (0, 60),
        "Regular": (60, 160),
        "Extension": (160, 260),
        "CFI": (260, 360),
        "4-Vertex_Condition": (360, 380),
        "Distance_Regular": (380, 400),
        "Reliability": (400, 800),
    }

    def __init__(self, save_dir: str):
        super().__init__()
        self.save_dir = save_dir
        self.prepare_dataset()
        self.graphs = self.load_and_process_graphs()

    def get_raw_dataset_path(self):
        return os.path.join(self.save_dir, "brec_nonGNN.npy")

    def dataset_is_downloaded(self):
        return os.path.exists(self.get_raw_dataset_path())

    def download_dataset_if_needed(self):
        if not self.dataset_is_downloaded():
            create_folder_if_not_exists(self.save_dir)
            # Download the dataset
            print("Downloading the dataset")
            download_file(
                "https://github.com/GraphPKU/BREC/raw/966b5ed5c27bf6372ea081f90ef8c8b2a3342ebc/Non-GNNs/brec_nonGNN.npy",
                self.get_raw_dataset_path(),
            )

    def prepare_dataset(self):
        self.download_dataset_if_needed()

    def load_and_process_graphs(self):
        print("Loading and processing graphs")
        graphs_raw = np.load(self.get_raw_dataset_path(), allow_pickle=True)
        print("Loaded and processed graphs")
        return graphs_raw

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        """
        Pair of graphs with index idx.
        :param idx: index of the pair of graphs.
        """
        return self.graphs[idx]


if __name__ == "__main__":
    dataset = BRECDataset(save_dir="../../data/BREC")
