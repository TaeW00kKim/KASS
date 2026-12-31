import os
import importlib
from pathlib import Path

from typing import TYPE_CHECKING, Type

if TYPE_CHECKING:
    from Models.BaseModel import BaseModel

MODEL_REGISTRY: dict[str, Type["BaseModel"]] = {}

def import_all_models():

    base_dir = Path(__file__).resolve().parent
    model_dirs = os.listdir(base_dir)

    for dir_name in model_dirs:

        if dir_name == "__pycache__":
            continue

        dir_path = os.path.join(base_dir, dir_name)

        if not os.path.isdir(dir_path):
            continue

        for file_name in os.listdir(dir_path):

            if (not file_name.endswith(".py")) or (file_name == "__init__.py"):
                continue
            
            importlib.import_module(f"Models.{dir_name}.{file_name[:-3]}")

def get_all_models() -> dict[str, Type["BaseModel"]]:
    return MODEL_REGISTRY.copy()