"""
path_hub.py

Centralized *path manager* used throughout the project to keep file and
directory names consistent.

Given a dataset name, a model name and a unique experiment `signature`,
the class provides convenient properties pointing to:

    • checkpoint_base_dir   checkpoints/<data>/<model>/
    • run_dir               <base>/<signature>/
    • log_path              <run_dir>/run.log
    • cfg_path              <run_dir>/config.json
    • ckpt_path             <run_dir>/model.pt
    • result_path           <run_dir>/result.csv

The constructor will automatically:

    1. Create the base checkpoint directory if it does not exist.
    2. Touch an empty *.log* file so that downstream code can simply
       append to it without worrying about “file not found” errors.
"""

import os

from utils import io


class PathHub:
    """
    Parameters
    ----------
    data_name   : str
        Identifier of the dataset, e.g. "ml-1m".
    model_name  : str
        Identifier of the model / algorithm, e.g. "DIN".
    signature   : str
        Short hash or experiment tag that disambiguates runs with the
        same data+model but different hyper-parameters.
    """

    def __init__(self, data_name: str, model_name: str, signature: str):
        self.data_name = data_name
        self.model_name = model_name
        self.signature = signature

        os.makedirs(self.checkpoint_base_dir, exist_ok=True)
        os.makedirs(self.run_dir, exist_ok=True)

        io.file_save(self.log_path, '')

    # ---------------------------------------------------------------------
    # Path helpers (lazy properties)
    # ---------------------------------------------------------------------
    @property
    def checkpoint_base_dir(self) -> str:
        """
        Root directory that stores *all* artefacts for the given
        (data, model) pair.

            checkpoints/<data_name>/<model_name>/
        """
        return os.path.join("checkpoints", self.data_name, self.model_name)

    @property
    def run_dir(self) -> str:
        return os.path.join(self.checkpoint_base_dir, self.signature)

    @property
    def cfg_path(self) -> str:
        """
        Path where the JSON serialized configuration will be saved.
        """
        return os.path.join(self.run_dir, "config.json")

    @property
    def log_path(self) -> str:
        """
        Path where the execution log will be saved.
        """
        return os.path.join(self.run_dir, "run.log")

    @property
    def ckpt_path(self) -> str:
        """
        Path where the model checkpoint will be saved.
        """
        return os.path.join(self.run_dir, "model.pt")

    @property
    def result_path(self) -> str:
        """
        Path where tabular evaluation results (CSV) will be stored.
        """
        return os.path.join(self.run_dir, "result.csv")
