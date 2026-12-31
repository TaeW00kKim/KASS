from Metrics.BaseMetric import BaseMetric
from Datasets._types import Types, ProblemTypes
import numpy as np
import pandas as pd
from typing import Tuple, Optional

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier, XGBRegressor


class MLEfficacy(BaseMetric):
    
    def __init__(self, problem_type: ProblemTypes, target_col: str, val_ratio: float = 1/9.0, seed: int = 42):
        super().__init__()
        self.problem_type = problem_type
        self.target_col = target_col
        self.val_ratio = val_ratio
        self.seed = seed
    
    def _calculate(self, original: pd.DataFrame, synthetic: pd.DataFrame,
                   types: dict[str, Types]) -> dict:

        train_val_df = synthetic
        test_df = original

        # Split train / validation / test set
        train_df, val_df = self._split_train_val(train_val_df)
        train_X, train_y, val_X, val_y, test_X, test_y, target_encoder = self._preprocess(train_df, val_df, test_df, types)

        # Load model & Fit
        params = {
            "tree_method": "gpu_hist", 
            "early_stopping_rounds": 5, 
            "verbosity": 0,
            "random_state": self.seed
        }
        
        if self.problem_type == ProblemTypes.REGRESSION:
            model = XGBRegressor(objective='reg:squarederror', **params)
        
        elif self.problem_type == ProblemTypes.MULTICLASS:
            model = XGBClassifier(objective='multi:softmax', num_class=len(np.unique(train_y)), **params)

        else:
            model = XGBClassifier(objective='binary:logistic', **params)
        
        model.fit(train_X, train_y, eval_set=[(val_X, val_y)], verbose=False)

        # Predict
        pred_y = model.predict(test_X, iteration_range=(0, model.best_iteration + 1))

        if self.problem_type == ProblemTypes.REGRESSION:
            pred_y = target_encoder.inverse_transform(pred_y.reshape(-1, 1)).reshape(-1)

        return self._calculate_metrics(test_y, pred_y)

    def _split_train_val(
        self, 
        train_val_df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:

        train_val_X = train_val_df.drop(columns=[self.target_col])
        train_val_y = train_val_df[self.target_col]

        if self.problem_type == ProblemTypes.REGRESSION:
            train_X, val_X, train_y, val_y = train_test_split(
                train_val_X, train_val_y, test_size=self.val_ratio, random_state=self.seed
            )

            train_df = pd.concat([train_X, train_y], axis=1)
            val_df = pd.concat([val_X, val_y], axis=1)

        else:
            train_val_y = train_val_df[self.target_col]
            vc = train_val_y.value_counts()

            rare_classes = vc[vc < 2].index
            rare_df = train_val_df[train_val_y.isin(rare_classes)]
            common_df = train_val_df[~train_val_y.isin(rare_classes)]

            common_X = common_df.drop(columns=[self.target_col])
            common_y = common_df[self.target_col]
            adjusted_val_ratio = self.val_ratio * (len(train_val_y) / len(common_df))
            common_X_train, val_X, common_y_train, val_y = train_test_split(
                common_X, common_y, test_size=adjusted_val_ratio, stratify=common_y, random_state=self.seed
            )

            train_df = pd.concat([common_X_train, common_y_train], axis=1)
            train_df = pd.concat([train_df, rare_df], axis=0)
            val_df   = pd.concat([val_X, val_y], axis=1)
        
        return train_df, val_df

    def _preprocess(
        self, 
        train_df: pd.DataFrame, 
        val_df: pd.DataFrame, 
        test_df: pd.DataFrame, 
        types: dict[str, Types]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
        np.ndarray, np.ndarray, np.ndarray,
        Optional[StandardScaler]]:

        # Initialize Containers for X & y
        train_X = []
        train_y = None
        val_X = []
        val_y = None
        test_X = []
        test_y = None
        target_encoder = None

        # Preprocess each column
        for col, col_type in types.items():

            # Get values for each set
            col_train_values = train_df[col].to_numpy().reshape(-1, 1)
            col_val_values = val_df[col].to_numpy().reshape(-1, 1)
            col_test_values = test_df[col].to_numpy().reshape(-1, 1)

            # Preprocess target column
            if col == self.target_col:
                if col_type == Types.CATEGORY:
                    
                    train_y = col_train_values.reshape(-1)
                    val_y = col_val_values.reshape(-1)
                    test_y = col_test_values.reshape(-1)

                    label_to_code = {}

                    for label in pd.unique(train_y):
                        label_to_code[label] = len(label_to_code)

                    for label in pd.unique(np.concatenate([val_y, test_y])):
                        if label not in label_to_code:
                            label_to_code[label] = len(label_to_code)

                    train_y = np.array([label_to_code[label] for label in train_y], dtype=int)
                    val_y = np.array([label_to_code[label] for label in val_y], dtype=int)
                    test_y = np.array([label_to_code[label] for label in test_y], dtype=int)


                else:
                    target_encoder = StandardScaler()
                    target_encoder.fit(col_train_values)
                    train_y = target_encoder.transform(col_train_values)
                    val_y = target_encoder.transform(col_val_values)
                    test_y = col_test_values

                # Reshape to 1D array
                train_y = train_y.reshape(-1)
                val_y = val_y.reshape(-1)
                test_y = test_y.reshape(-1)
                continue

            # Preprocess other columns
            col_encoder = None
            if col_type == Types.CATEGORY:
                col_encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            else:
                col_encoder = StandardScaler()

            col_encoder.fit(col_train_values)
            train_X.append(col_encoder.transform(col_train_values))
            val_X.append(col_encoder.transform(col_val_values))
            test_X.append(col_encoder.transform(col_test_values))

        train_X = np.column_stack(train_X)
        val_X = np.column_stack(val_X)
        test_X = np.column_stack(test_X)

        return train_X, train_y, val_X, val_y, test_X, test_y, target_encoder

    def _calculate_metrics(
        self, 
        test_y: np.ndarray, 
        pred_y: np.ndarray
    ) -> dict:

        if self.problem_type == ProblemTypes.REGRESSION:
            return {
                "MLE:MSE": mean_squared_error(test_y, pred_y),
                "MLE:RMSE": float(np.sqrt(mean_squared_error(test_y, pred_y))),
                "MLE:MAE": mean_absolute_error(test_y, pred_y),
                "MLE:R2": r2_score(test_y, pred_y)
            }
            
        elif self.problem_type == ProblemTypes.MULTICLASS:
            result = {
                "MLE:Accuracy": accuracy_score(test_y, pred_y),
                "MLE:Precision": precision_score(test_y, pred_y, average='macro'),
                "MLE:Recall": recall_score(test_y, pred_y, average='macro'),
                "MLE:F1": f1_score(test_y, pred_y, average='macro'),
                "MLE:Weighted-F1": f1_score(test_y, pred_y, average='weighted'),
            }
            return result

        else:
            return {
                "MLE:Accuracy": accuracy_score(test_y, pred_y),
                "MLE:Precision": precision_score(test_y, pred_y, average='binary'),
                "MLE:Recall": recall_score(test_y, pred_y, average='binary'),
                "MLE:F1": f1_score(test_y, pred_y, average='binary'),
                "MLE:Weighted-F1": f1_score(test_y, pred_y, average='weighted')
            }