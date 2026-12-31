import numpy as np
import pandas as pd
from scipy import stats

from Datasets._types import Types


def generate_simulation_data(
    cluster_config, rho=(0.85, 0.85), seed=67, log_shift=2.4, log_sigma=0.45,
    category_probs=((0.90, 0.08, 0.02), (0.02, 0.08, 0.90)),
    geom_p=1 / 20,
):

    rng = np.random.default_rng(seed)
    active_subsets = ([1, 2, 3, 4, 5], [1, 2, 6, 7, 8])
    blocks, labels = [], []
    for cluster, subset in enumerate(active_subsets, start=1):
        n, cluster_rho = cluster_config[cluster - 1], rho[cluster - 1]
        corr = np.eye(8)
        indices = np.asarray(subset) - 1
        corr[np.ix_(indices, indices)] = cluster_rho
        np.fill_diagonal(corr, 1)
        z = rng.standard_normal((n, 8)) @ np.linalg.cholesky(corr).T
        blocks.append(stats.norm.cdf(z))
        labels.extend([str(cluster)] * n)

    eps = np.finfo(float).eps
    u = np.clip(np.vstack(blocks), eps, 1 - eps)
    cluster_labels = np.asarray(labels)

    # X1, X2: common categorical variables
    cutpoints = np.cumsum(category_probs, axis=1)[:, :-1]
    cutpoints = cutpoints[np.asarray(labels, dtype=int) - 1]
    data = {
        f"X{j}": np.asarray(list("ABC"))[
            (u[:, j - 1, None] > cutpoints).sum(axis=1)
        ]
        for j in (1, 2)
    }

    # X3, X4, X6, X7: log-normal
    data.update({
        f"X{j}": stats.lognorm.ppf(
            u[:, j - 1], s=log_sigma,
            scale=np.exp(log_shift * (cluster_labels == ("1" if j in (3, 4) else "2"))),
        )
        for j in (3, 4, 6, 7)
    })

    # X5, X8: geometric
    data.update({
        f"X{j}": stats.geom.ppf(u[:, j - 1], p=geom_p).astype(np.int64)
        for j in (5, 8)
    })
    data["cluster"] = labels

    types = {
        f"X{j}": Types.CATEGORY if j <= 2 else Types.INTEGER if j in (5, 8) else Types.REAL
        for j in range(1, 9)
    }
    types["cluster"] = Types.CATEGORY
    df = pd.DataFrame(data, columns=list(types)).astype(
        {col: kind.pandas_dtype for col, kind in types.items()}
    )
    return df, types
