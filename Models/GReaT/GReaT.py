import pandas as pd
import torch

from be_great import GReaT as great_model

from Datasets._types import Types
from Models.BaseModel import BaseModel


class GReaT(BaseModel):

    def __init__(
        self,
        save_dir: str,
        llm: str = "distilgpt2",
        epochs: int = 100,
        batch_size: int = 32,
        efficient_finetuning: str = "",
        float_precision: int | None = None,
        report_to: list[str] = [],
        max_length: int = 512
    ):
        super().__init__(save_dir=save_dir)

        self.model_kwargs = dict(
            llm=llm,
            experiment_dir=save_dir,
            epochs=epochs,
            batch_size=batch_size,
            efficient_finetuning=efficient_finetuning,
            float_precision=float_precision,
            report_to=report_to.copy(),
            save_total_limit=1
        )
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.max_length = max_length

        self.model = None
        self.category_values = {}

    def _fit(self, df: pd.DataFrame, types: dict[str, Types]):

        self.category_values = {
            col: set(df[col].astype(str))
            for col, col_type in types.items()
            if col_type == Types.CATEGORY
        }
        self.model = great_model(**self.model_kwargs)
        self.model.fit(df.reset_index(drop=True))

    def _generate(self, n: int) -> pd.DataFrame:

        results = []
        n_valid = retry = 0

        while n_valid < n:

            samples = self.model.sample(
                n_samples=n - n_valid,
                max_length=self.max_length,
                drop_nan=True,
                device=self.device,
            )

            valid = pd.Series(True, index=samples.index)
            for col, values in self.category_values.items():
                valid &= samples[col].astype(str).isin(values)
            
            accepted = samples.loc[valid].head(n - n_valid)
            if len(accepted):
                results.append(accepted)
                n_valid += len(accepted)
                retry = 0
            else:
                retry += 1

            self.logger.info(
                "GReaT sampling: accepted=%d/%d, retry=%d/100",
                n_valid, n, retry,
            )
            if retry >= 100:
                raise RuntimeError(
                    "GReaT returned no category-valid rows for 100 consecutive attempts "
                    f"({n_valid}/{n} rows collected)."
                )

        return pd.concat(results, ignore_index=True)
