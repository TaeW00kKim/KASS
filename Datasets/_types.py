import numpy as np
from enum import Enum

TYPES_JSON_FILE = "types.json"

class Types(str, Enum):
    CATEGORY = "Category"
    INTEGER = "Integer"
    REAL = "Real"

    @property
    def is_numeric(self) -> bool:
        return self in (Types.INTEGER, Types.REAL)

    @property
    def pandas_dtype(self):
        if self == Types.CATEGORY:
            return "string"
        if self == Types.INTEGER:
            return np.int64
        if self == Types.REAL:
            return np.float64
        raise ValueError(f"Unknown type: {self}")


class ProblemTypes(str, Enum):
    BINCLASS = "Binary Classification"
    MULTICLASS = "Multiclass Classification"
    REGRESSION = "Regression"