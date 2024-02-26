import os
import zipfile

import requests
from tqdm import tqdm


def create_folder_if_not_exists(path: str):
    os.makedirs(path, exist_ok=True)


def download_file(url: str, filepath: str):
    response = requests.get(url, stream=True)
    # Size in bytes
    total_size = int(response.headers.get('content-length', 0))
    block_size = 1024
    # Downloading using progress bar
    with tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
        with open(filepath, "wb") as file:
            for data in response.iter_content(block_size):
                file.write(data)
                pbar.update(len(data))

    if total_size != 0 and pbar.n != total_size:
        raise RuntimeError(f"Error while downloading the file {url}")


def unzip_file(filepath: str, extract_to: str):
    with zipfile.ZipFile(filepath, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
