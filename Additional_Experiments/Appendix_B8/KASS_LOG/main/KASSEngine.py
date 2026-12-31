import random
import numpy as np
import pandas as pd
from typing import Optional, Set, Any, Tuple, List, Callable, Literal

from pyroaring import BitMap
from sklearn.metrics import normalized_mutual_info_score
from sklearn.preprocessing import KBinsDiscretizer
from scipy.stats import gaussian_kde
from kneed import KneeLocator

from Datasets._types import Types

class KASSEngine:
    
    def __init__(
        self,
        k: int,
        eta: Optional[int],
        nmi_threshold: Optional[float],
        nmi_auto_selection: Literal['elbow', 'quantile'],
        tolerance : int,
        binning_method : Literal['kmeans', 'quantile', 'uniform'] = "kmeans",
        max_n_bins: Optional[int] = None,
        recon_method : Literal['kde', 'uniform', 'resampling'] = "kde",
        recon_max_attempts: int = 20,
        sampling_order = None
    ):  

        # Hyper Parameters
        self.k : int = k
        self.eta: Optional[int] = eta
        self.sampling_order = sampling_order
        self.nmi_threshold: Optional[float] = nmi_threshold
        self.nmi_auto_selection: Literal['elbow', 'quantile'] = nmi_auto_selection
        self.tolerance: int = tolerance
        self.binning_method: str = binning_method
        self.max_n_bins: Optional[int] = max_n_bins
        self.recon_method: str = recon_method
        self._recon_func: Callable = None
        self.recon_max_attempts: int = recon_max_attempts

        self.types: dict[str, Types] = None
        self.col_list: list[str] = None
        self.col_np: dict[str, np.ndarray] = None

        self.before_binning_np: dict[str, np.ndarray] = None
        self.bin_widths: dict[str, np.ndarray] = None
        self.bin_edges: dict[str, np.ndarray] = None

        self.all_rows: BitMap = None
        self.bitmaps: dict[str, dict[str, BitMap]] = None
        
        self.drop_orders: dict[str, list[str]] = None

        # For analysis of model
        self.restart_count: int = 0
        self.condition_logs = []

    def fit(self, df: pd.DataFrame, types: dict[str, Types]):

        self.types = types
        self.col_list = df.columns.to_list()

        # Preprocessing
        self.col_np = {}
        self.binned_col_list = []
        self.before_binning_np = {}
        self.bin_widths = {}
        self.bin_edges = {}

        for col in self.col_list:

            nunique_vals = df[col].value_counts()
            unique_ratio = len(nunique_vals) / len(df)
            single_ratio = (nunique_vals == 1).sum() / len(nunique_vals)

            if types[col].is_numeric and unique_ratio >= 0.5 and single_ratio >= 0.5:
                self.binned_col_list.append(col)
                self.before_binning_np[col] = df[col].to_numpy()

                _bin_codes, _bin_edges, _bin_widths = self._binning(x=self.before_binning_np[col])
                self.col_np[col] = _bin_codes
                self.bin_widths[col] = _bin_widths
                self.bin_edges[col] = _bin_edges
            
            else:
                self.col_np[col] = df[col].to_numpy()

        self.eta = len(self.col_list) if self.eta is None else int(self.eta)
        self.eta = max(1, min(self.eta, len(self.col_list)))

        self._build_bitmaps()
        self._build_drop_orders()
        self._prepare_recon_func()

    def generate(
        self,
        n: int,
        progress_callback: Callable[[int], None]
    ) -> pd.DataFrame:

        result = []
        self.condition_logs = []
        n_failed = 0
        self.restart_count = 0

        while len(result) < n:

            steps = []

            # Flag
            retry = False

            if self.sampling_order is None:
                _random_col_list = random.sample(self.col_list, k=len(self.col_list))
            else:
                _random_col_list = self.sampling_order

            # Sampling each column values from its conditional probs
            cond_sample = {}
            out_sample = {}
            for col in _random_col_list:

                _safe_uniq, _safe_counts, _safe_rows, kept_conditions = self._find_safe_histogram(
                    target_col=col, conditions=cond_sample
                )
                
                if len(_safe_uniq) == 0:
                    retry = True
                    break

                steps.append({
                    "variable": col,
                    "conditions": kept_conditions,
                })
                
                chosen = np.random.choice(_safe_uniq, p=_safe_counts/_safe_counts.sum())
                cond_sample[col] = chosen

                if col in self.binned_col_list:

                    r_final = _safe_rows & self.bitmaps[col][chosen]

                    idx = r_final.to_array()
                    pool = self.before_binning_np[col][idx]

                    lo = self.bin_edges[col][chosen]
                    hi = self.bin_edges[col][chosen + 1]

                    x = self._recon_func(pool=pool, lo=lo, hi=hi)

                    out_sample[col] = x
                else:
                    out_sample[col] = chosen

            if not retry:
                n_failed = 0
                progress_callback(1)
                result.append(out_sample)
                self.condition_logs.append(steps)

            else:
                self.restart_count += 1

                n_failed += 1
                
                if n_failed >= self.tolerance:
                    raise Exception(
                        f"Sampling has failed {n_failed} consecutive times."
                        "The original dataset is not suitable for sampling."
                    )
        
        return pd.DataFrame(result, columns=self.col_list)

    def _find_safe_histogram(self, target_col: str, conditions: dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, BitMap, List[str]]:

        conditions = conditions.copy()
        ban_total = set()
        drop_order = [c for c in self.drop_orders[target_col] if c in conditions]

        for d_i in range(len(drop_order)+1):

            if d_i == self.eta:
                break

            _cond_rows = self._rows_for_conditions(conditions=conditions)
            _cond_uniq, _cond_counts = self._conditional_histogram(col=target_col, rows=_cond_rows)
            _safe_uniq, _safe_counts = self._safe_candidates(uniq=_cond_uniq, counts=_cond_counts, ban=ban_total, k=self.k)

            if len(_safe_uniq) > 0:
                return _safe_uniq, _safe_counts, _cond_rows, list(conditions)

            if d_i == len(drop_order):
                return np.array([]), np.array([]), BitMap(), []

            ban_t = self._risky_candidates(uniq=_cond_uniq, counts=_cond_counts, k=self.k)
            ban_total.update(ban_t)
            del conditions[drop_order[d_i]]
        
        # Binary Search
        left = self.eta
        right = len(drop_order)
        best_uniq = np.array([])
        best_counts = np.array([])
        best_rows = BitMap()
        best_conditions = []

        while left <= right:
            mid = (left + right) // 2
            temp_conditions = {k: conditions[k] for k in conditions.keys() if k not in drop_order[:mid]}
            temp_rows = self._rows_for_conditions(conditions=temp_conditions)
            temp_uniq, temp_counts = self._conditional_histogram(col=target_col, rows=temp_rows)
            temp_safe_uniq, temp_safe_counts = self._safe_candidates(uniq=temp_uniq, counts=temp_counts, ban=ban_total, k=1)

            if len(temp_safe_uniq) > 0:
                right = mid - 1
                best_uniq = temp_safe_uniq
                best_counts = temp_safe_counts
                best_rows = temp_rows
                best_conditions = list(temp_conditions)
            else:
                left = mid + 1

        return best_uniq, best_counts, best_rows, best_conditions

    def _rows_for_conditions(self, conditions: dict[str, Any]) -> BitMap:

        rows = self.all_rows
        for c, v in conditions.items():
            rows = rows & self.bitmaps[c][v]
            if rows.get_statistics()['cardinality'] == 0:
                break
        return rows

    def _conditional_histogram(self, col: str, rows: BitMap) -> Tuple[np.ndarray, np.ndarray]:

        if rows.get_statistics()['cardinality'] == 0:
            return np.array([]), np.array([])

        idx = rows.to_array()
        vals = self.col_np[col][idx]
        uniq, counts = np.unique(vals, return_counts=True)
        return uniq, counts

    def _risky_candidates(self, uniq: np.ndarray, counts: np.ndarray, k: int) -> List:

        if uniq.size == 0:
            return []
        
        mask = (counts > 0) & (counts < k)
        return uniq[mask].tolist()

    def _safe_candidates(self, uniq: np.ndarray, counts: np.ndarray, ban: Set, k: int) -> Tuple[np.ndarray, np.ndarray]:

        if uniq.size == 0:
            return np.array([]), np.array([])

        ok = counts >= k
        if ban:
            ok = ok & ~np.isin(uniq, list(ban))

        if not ok.any():
            return np.array([]), np.array([])

        return uniq[ok], counts[ok]

    def _build_bitmaps(self):

        N = len(self.col_np[self.col_list[0]])
        self.all_rows = BitMap(range(N))
        self.bitmaps = {}

        for col in self.col_list:

            uniq, inv = np.unique(self.col_np[col], return_inverse=True)

            d = {}
            for u_idx, u_val in enumerate(uniq):
                rows = np.where(inv == u_idx)[0]
                d[u_val] = BitMap(rows)

            self.bitmaps[col] = d

    def _elbow_cutoff_kneed(self, mi_arr: np.ndarray, S: int = 1) -> float:

        kl = KneeLocator(np.arange(len(mi_arr)), mi_arr, S=S, curve="convex", direction="decreasing")
        idx = kl.elbow
        
        if idx is None or idx == len(mi_arr) - 1 or idx == 0:
            raise Exception("Cannot determine nmi_threshold automatically. Please set nmi_threshold manually.")

        return mi_arr[idx]

    def _build_drop_orders(self):

        self.drop_orders = {}
        self._mi_list = []
        self._mi_matrix = {c: {} for c in self.col_list}

        for i, c1 in enumerate(self.col_list):
            for c2 in self.col_list[i+1:]:
                v = normalized_mutual_info_score(
                    self.col_np[c1],
                    self.col_np[c2],
                    average_method="arithmetic"
                )
                self._mi_matrix[c1][c2] = v
                self._mi_matrix[c2][c1] = v
                self._mi_list.append(v)
        
        self._mi_list = np.sort(self._mi_list)[::-1]

        if self.nmi_threshold is None:
            if self.nmi_auto_selection == "elbow":
                self.nmi_threshold = self._elbow_cutoff_kneed(self._mi_list)

            elif self.nmi_auto_selection == "quantile":
                self.nmi_threshold = np.quantile(self._mi_list, 0.95)

            else:
                raise NotImplementedError()
        
        for c in self.col_list:
            items = [(c2, self._mi_matrix[c][c2]) for c2 in self.col_list if c2 != c]
            self.drop_orders[c] = [
                c2 for (c2, v) in sorted(items, key=lambda x: x[1])
                if v < self.nmi_threshold
            ]

    def _prepare_recon_func(self):

        self._recon_func = {
            "kde": self._recon_kde,
            "uniform": self._recon_uniform,
            "resampling": self._recon_resampling
        }[self.recon_method]

    def _binning(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

        x = x.astype(float)
        X = x.reshape(-1, 1)

        n = len(x)
        
        if self.max_n_bins is None:
            n_bins = int(2.0 * np.cbrt(n))
        else:
            n_bins = self.max_n_bins

        kbins = KBinsDiscretizer(
            n_bins=n_bins,
            encode="ordinal",
            strategy=self.binning_method
        )

        bin_codes = kbins.fit_transform(X).astype(int).ravel()
        internal_edges = kbins.bin_edges_[0][1:-1]
        bin_edges = np.concatenate(([x.min()], internal_edges, [x.max()]))
        bin_widths = np.diff(bin_edges)

        return bin_codes, bin_edges, bin_widths

    def _recon_kde(self, pool: np.ndarray, lo: float, hi: float):

        x = None
        attempts = 0

        try:

            kde = gaussian_kde(dataset=pool)
            
            while attempts < self.recon_max_attempts:
                x = kde.resample(1)[0, 0]
                if lo <= x <= hi:
                    break
                attempts += 1
        
            if attempts == self.recon_max_attempts:
                x = pool[np.random.randint(len(pool))]

        except Exception:
            x = pool[np.random.randint(len(pool))]

        return x

    def _recon_uniform(self, pool: np.ndarray, lo: float, hi: float):
        return float(np.random.uniform(lo, hi))

    def _recon_resampling(self, pool: np.ndarray, lo: float, hi: float):
        return pool[np.random.randint(len(pool))]