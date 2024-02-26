import os

import networkx as nx
import numpy as np
from torch.utils.data.dataset import Dataset
from tqdm import tqdm

from utils import create_folder_if_not_exists, download_file, unzip_file


class BRECDataset(Dataset):
    def __init__(self, save_dir: str):
        super().__init__()
        self.save_dir = save_dir
        self.prepare_dataset()
        self.graphs = self.load_and_process_graphs()

    def get_raw_dataset_path(self):
        return os.path.join(self.save_dir, "raw")

    def get_raw_dataset_zip_path(self):
        return os.path.join(self.get_raw_dataset_path(), "BREC_data_all.zip")

    def dataset_is_downloaded(self):
        raw_dataset_path = self.get_raw_dataset_path()
        dataset_exists = (os.path.exists(os.path.join(raw_dataset_path, "brec_v3.npy"))
                          and os.path.exists(os.path.join(raw_dataset_path, "brec_v3_3wl.npy"))
                          and os.path.exists(os.path.join(raw_dataset_path, "brec_v3_no4v_60cfi.npy")))
        return dataset_exists

    def download_dataset_if_needed(self):
        if not self.dataset_is_downloaded():
            raw_dataset_path = self.get_raw_dataset_path()
            create_folder_if_not_exists(raw_dataset_path)
            # Download the dataset
            download_file("https://github.com/GraphPKU/BREC/raw/Release/BREC_data_all.zip",
                          self.get_raw_dataset_zip_path())
            # Unzip the dataset
            unzip_file(self.get_raw_dataset_zip_path(), raw_dataset_path)
            # Remove the zip file
            os.remove(self.get_raw_dataset_zip_path())

    def prepare_dataset(self):
        self.download_dataset_if_needed()

    def load_and_process_graphs(self):
        raw_dataset_path = self.get_raw_dataset_path()
        graphs_raw = np.load(os.path.join(raw_dataset_path, "brec_v3.npy"), allow_pickle=True)
        print("Loading and processing graphs")
        graphs = [nx.from_graph6_bytes(x) for x in tqdm(graphs_raw)]
        return graphs

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx]


if __name__ == '__main__':
    dataset = BRECDataset(save_dir="../../data")
