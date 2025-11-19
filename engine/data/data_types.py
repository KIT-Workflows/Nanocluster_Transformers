import pandas as pd
from typing import Dict, List, Optional, Tuple
import numpy as np


class TabularData:
    """
    A custom container for tabular feature data (X) that holds the dataframe
    and metadata about categorical and continuous columns.
    """
    def __init__(
        self,
        data: pd.DataFrame,
        cat_cols: List[str],
        cont_cols: List[str],
    ):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input data must be a pandas DataFrame.")

        # Verify that all specified columns exist in the dataframe
        all_feature_cols = cat_cols + cont_cols
        if not set(all_feature_cols).issubset(set(data.columns)):
            missing_cols = set(all_feature_cols) - set(data.columns)
            raise ValueError(f"Columns not found in dataframe: {missing_cols}")

        self.data = data
        self.cat_cols = cat_cols
        self.cont_cols = cont_cols

    @property
    def shape(self):
        """Returns the shape of the underlying data."""
        return self.data.shape

    @property
    def cat_data(self) -> pd.DataFrame:
        """Returns the categorical part of the data."""
        if not self.cat_cols:
            return pd.DataFrame(index=self.data.index)
        return self.data[self.cat_cols]

    @property
    def cont_data(self) -> pd.DataFrame:
        """Returns the continuous part of the data."""
        if not self.cont_cols:
            return pd.DataFrame(index=self.data.index)
        return self.data[self.cont_cols]

    @property
    def continuous_dim(self) -> int:
        """Returns the number of continuous features."""
        return len(self.cont_cols)

    def to_model_input(self) -> Dict[str, np.ndarray]:
        """
        Converts the data into a dictionary format suitable for the model,
        separating categorical and continuous features.
        """
        return {
            "categorical": self.cat_data.to_numpy(),
            "continuous": self.cont_data.to_numpy()
        }

    def get_subset(self, indices: List[int]) -> 'TabularData':
        """
        Returns a new TabularData object containing a subset of the data.
        """
        return TabularData(
            data=self.data.iloc[indices],
            cat_cols=self.cat_cols,
            cont_cols=self.cont_cols
        )

    def __repr__(self):
        return (f"TabularData(shape={self.shape}, "
                f"n_cat={len(self.cat_cols)}, n_cont={len(self.cont_cols)})")


class BaseData:
    """Base class for shared data properties and validation."""
    _is_trainable: bool = False

    def __init__(self, X: TabularData, y: pd.DataFrame, y_unscaled: Optional[pd.DataFrame] = None):
        if not isinstance(X, TabularData):
            raise TypeError("X must be a TabularData object.")
        if not isinstance(y, pd.DataFrame):
            raise TypeError("y must be a pandas DataFrame.")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of rows.")

        self.X = X
        self.y = y
        self.y_unscaled = y_unscaled

    def get_training_data(self) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """
        Returns data formatted for training, raising an error if the data is not trainable.
        """
        if not self._is_trainable:
            raise TypeError(f"Data of type '{self.__class__.__name__}' is not intended for training.")
        return self.X.to_model_input(), self.y.to_numpy()

    def get_prediction_data(self) -> Dict[str, np.ndarray]:
        """Returns feature data formatted for prediction."""
        return self.X.to_model_input()

    def __repr__(self):
        return f"{self.__class__.__name__}(X={self.X}, y_shape={self.y.shape}, trainable={self._is_trainable})"

class PretrainingData(BaseData):
    """Data for the initial model pre-training phase (e.g., onemetal dataset)."""
    _is_trainable = True

class FinetuningData(BaseData):
    """Data for the model fine-tuning phase (e.g., bimetal dataset)."""
    _is_trainable = True

class HoldoutData(BaseData):
    """Held-out data for final model evaluation (e.g., bimetal external test set)."""
    pass

class ConformalPredictionData:
    """A container for data splits required by conformal prediction workflows."""
    def __init__(
        self,
        proper_train_data: BaseData,
        calibration_data: BaseData,
        holdout_data: HoldoutData
    ):
        if not isinstance(proper_train_data, BaseData):
            raise TypeError("proper_train_data must be a BaseData object.")
        if not isinstance(calibration_data, BaseData):
            raise TypeError("calibration_data must be a BaseData object.")
        if not isinstance(holdout_data, HoldoutData):
            raise TypeError("holdout_data must be a HoldoutData object.")
            
        self.proper_train = proper_train_data
        self.calibration = calibration_data
        self.holdout = holdout_data

    def __repr__(self):
        return (
            f"ConformalPredictionData(\n"
            f"  proper_train={self.proper_train},\n"
            f"  calibration={self.calibration},\n"
            f"  holdout={self.holdout}\n)"
        )

class TrainingPipelineData:
    """
    A top-level container for all data required in the transfer learning pipeline.
    It enforces the separation of pre-training and fine-tuning/evaluation data.
    """
    def __init__(
        self,
        pretraining: Dict[str, PretrainingData],
        finetuning: FinetuningData,
        holdout: HoldoutData,
        cat_cardinalities: Dict[str, int],
        feature_scaler,
        target_scaler,
    ):
        if not all(isinstance(d, PretrainingData) for d in pretraining.values()):
            raise TypeError("All datasets in 'pretraining' must be of type PretrainingData.")
        if not isinstance(finetuning, FinetuningData):
            raise TypeError("The 'finetuning' dataset must be of type FinetuningData.")
        if not isinstance(holdout, HoldoutData):
            raise TypeError("The 'holdout' dataset must be of type HoldoutData.")

        self.pretraining = pretraining
        self.finetuning = finetuning
        self.holdout = holdout
        self.cat_cardinalities = cat_cardinalities
        self.feature_scaler = feature_scaler
        self.target_scaler = target_scaler

    def __repr__(self):
        pretrain_repr = ',\n    '.join([f"'{k}': {v}" for k, v in self.pretraining.items()])
        return (
            f"TrainingPipelineData(\n"
            f"  pretraining={{\n    {pretrain_repr}\n  }},\n"
            f"  finetuning={self.finetuning},\n"
            f"  holdout={self.holdout},\n"
            f"  cat_cardinalities={list(self.cat_cardinalities.keys())}\n)"
        ) 