import pandas as pd

from Datasets._types import Types
from Models.BaseModel import BaseModel
from sdv.single_table import CTGANSynthesizer
from sdv.metadata import SingleTableMetadata

class CTGAN(BaseModel):

    def __init__(self, save_dir: str):
        super().__init__(save_dir=save_dir)
        self.model = None

    def _fit(self, df: pd.DataFrame, types: dict[str, Types]):
        metadata = self._build_metadata(df=df, types=types)

        self.model = CTGANSynthesizer(metadata)
        self.model.fit(df)

    def _generate(self, n: int) -> pd.DataFrame:
        return self.model.sample(num_rows=n)

    def _build_metadata(self, df: pd.DataFrame, types: dict[str, Types]) -> SingleTableMetadata:
        
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(data=df)

        for col in df.columns:
            col_type = types[col]
            if col_type.is_numeric:
                if col_type == Types.INTEGER:
                    metadata.update_column(column_name=col, sdtype="numerical", computer_representation="Int64")
                else:  # Types.REAL
                    metadata.update_column(column_name=col, sdtype="numerical", computer_representation="Float64")
            else:
                metadata.update_column(column_name=col, sdtype="categorical")

        metadata.validate()
        return metadata