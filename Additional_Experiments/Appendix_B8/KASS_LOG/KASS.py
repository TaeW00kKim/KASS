import time
import random
import multiprocessing as mp
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import Optional, Literal

from Datasets._types import Types
from Models.BaseModel import BaseModel
from Additional_Experiments.Appendix_B8.KASS_LOG.main.KASSEngine import KASSEngine
from multiprocessing import cpu_count, Value

_GLOBAL_KASS = None
_GLOBAL_KASS_COUNTER = None

def _kass_worker(args):
    n_i, seed = args
    np.random.seed(seed)
    random.seed(seed)

    def progress(delta: int):
        with _GLOBAL_KASS_COUNTER.get_lock():
            _GLOBAL_KASS_COUNTER.value += delta

    result = _GLOBAL_KASS.generate(n_i, progress_callback=progress)
    
    return result, _GLOBAL_KASS.restart_count, _GLOBAL_KASS.condition_logs

class KASS(BaseModel):
    
    def __init__(
        self,
        save_dir: str,
        k: int = 2,
        eta: Optional[int] = None,
        nmi_threshold: Optional[float] = None,
        nmi_auto_selection: Literal['elbow', 'quantile'] = "elbow",
        tolerance : int = 100,
        binning_method : Literal['kmeans', 'quantile', 'uniform'] = "kmeans",
        max_n_bins: Optional[int] = None,
        recon_method : Literal['kde', 'uniform', 'resampling'] = "kde",
        recon_max_attempts: int = 20,
        n_processes: Optional[int] = None,
        sampling_order = None
    ):  
        super().__init__(save_dir=save_dir)

        self.k: int = k
        self.eta: Optional[int] = eta
        self.sampling_order = sampling_order
        self.nmi_threshold: Optional[float] = nmi_threshold
        self.nmi_auto_selection: Literal['elbow', 'quantile'] = nmi_auto_selection
        self.tolerance: int = tolerance
        self.binning_method: str = binning_method
        self.max_n_bins: Optional[int] = max_n_bins
        self.recon_method: str = recon_method
        self.recon_max_attempts: int = recon_max_attempts
        self.n_processes: Optional[int] = n_processes

        self.kass_instance = None
        self.restart_rate = 0
        self.condition_logs = []
        self.effective_n_bins = None

    def _fit(self, df: pd.DataFrame, types: dict[str, Types]):
        
        self.kass_instance = KASSEngine(
            k=self.k,
            eta=self.eta,
            nmi_threshold=self.nmi_threshold,
            nmi_auto_selection=self.nmi_auto_selection,
            tolerance=self.tolerance,
            binning_method=self.binning_method,
            max_n_bins=self.max_n_bins,
            recon_method=self.recon_method,
            recon_max_attempts=self.recon_max_attempts,
            sampling_order=self.sampling_order
        )

        self.kass_instance.fit(df, types)

        self.effective_n_bins = {
            col: len(widths)
            for col, widths in self.kass_instance.bin_widths.items()
        }

    def _generate(self, n: int) -> pd.DataFrame:

        self.restart_rate = 0
        self.condition_logs = []

        # Define Number of Processes
        if self.n_processes is not None:
            n_procs = self.n_processes
        else:
            n_procs = cpu_count()
        
        if n_procs is None or n_procs <= 1:
            n_procs = 1
            self.logger.warning("n_procs <= 1. Running on single process.")

        # Define Tasks for multiprocessing
        q, r = divmod(n, n_procs)
        tasks = [(
            q + (s < r), 
            np.random.randint(0, 2**31 - 1, dtype=np.int32).item() + s
        ) for s in range(n_procs)]

        # Define Global Variables for multiprocessing
        global _GLOBAL_KASS, _GLOBAL_KASS_COUNTER
        _GLOBAL_KASS = self.kass_instance
        _GLOBAL_KASS_COUNTER = Value('i', 0)

        ctx = mp.get_context("fork")

        # Generate Synthetic Data
        try:
            with ctx.Pool(processes=n_procs) as pool, tqdm(total=n) as pbar:
                results = [
                    pool.apply_async(_kass_worker, args=(task,))
                    for task in tasks
                ]

                done = 0
                while any(not r.ready() for r in results):

                    with _GLOBAL_KASS_COUNTER.get_lock():
                        current = _GLOBAL_KASS_COUNTER.value

                    if current > done:
                        pbar.update(current - done)
                        done = current

                    time.sleep(0.2)

                with _GLOBAL_KASS_COUNTER.get_lock():
                    current = _GLOBAL_KASS_COUNTER.value

                worker_outputs = [r.get() for r in results]

                dfs = []
                total_restart_count = 0

                for df, _restart_count, logs in worker_outputs:
                    dfs.append(df)
                    total_restart_count += _restart_count
                    self.condition_logs.extend(logs)

                self.restart_rate = total_restart_count / n

                if current > done:
                    pbar.update(current - done)

        finally:
            _GLOBAL_KASS = None

        return pd.concat(dfs, ignore_index=True)