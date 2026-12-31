import os
import importlib
from pathlib import Path

from typing import TYPE_CHECKING, Type

if TYPE_CHECKING:
    from Datasets.BaseDataset import BaseDataset

DATASET_REGISTRY: dict[str, Type["BaseDataset"]] = {}

def import_all_datasets():

    base_dir = Path(__file__).resolve().parent
    dataset_dirs = os.listdir(base_dir)

    for dir_name in dataset_dirs:

        if dir_name == "__pycache__":
            continue

        dir_path = os.path.join(base_dir, dir_name)

        if not os.path.isdir(dir_path):
            continue

        for file_name in os.listdir(dir_path):

            if (not file_name.endswith(".py")) or (file_name == "__init__.py"):
                continue
            
            importlib.import_module(f"Datasets.{dir_name}.{file_name[:-3]}")

def get_all_datasets() -> dict[str, Type["BaseDataset"]]:
    return DATASET_REGISTRY.copy()