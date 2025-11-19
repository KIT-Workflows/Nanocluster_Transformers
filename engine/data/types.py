"""Type definitions and dataclasses for core data structures."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Union, Tuple, Any, TypeVar, Protocol
import numpy as np
import pandas as pd
from pathlib import Path

# Type variables
T = TypeVar('T')
DType = TypeVar('DType')

# Type aliases
ArrayLike = Union[np.ndarray, pd.Series, pd.DataFrame]
PathLike = Union[str, Path]
ModelInputDict = Dict[str, np.ndarray]


class Scaler(Protocol):
    """Protocol for scalers (StandardScaler, MinMaxScaler, etc.)."""
    def fit(self, X: ArrayLike) -> 'Scaler':
        ...
    
    def transform(self, X: ArrayLike) -> np.ndarray:
        ...
    
    def fit_transform(self, X: ArrayLike) -> np.ndarray:
        ...
    
    def inverse_transform(self, X: ArrayLike) -> np.ndarray:
        ...


@dataclass
class TabularData:
    """Container for tabular data with categorical and continuous features."""
    data: pd.DataFrame
    cat_cols: List[str]
    cont_cols: List[str]
    
    def __post_init__(self):
        """Validate the data structure after initialization."""
        # Validate column existence
        missing_cols = set(self.cat_cols + self.cont_cols) - set(self.data.columns)
        if missing_cols:
            raise ValueError(f"Columns {missing_cols} not found in data")
        
        # Set derived attributes
        self._categorical_dim = len(self.cat_cols)
        self._continuous_dim = len(self.cont_cols)
        self._shape = self.data.shape
    
    @property
    def categorical_dim(self) -> int:
        """Number of categorical features."""
        return self._categorical_dim
    
    @property
    def continuous_dim(self) -> int:
        """Number of continuous features."""
        return self._continuous_dim
    
    @property
    def shape(self) -> Tuple[int, int]:
        """Shape of the data (n_samples, n_features)."""
        return self._shape
    
    def to_model_input(self) -> ModelInputDict:
        """Convert to format expected by the model."""
        return {
            'categorical': self.data[self.cat_cols].values,
            'continuous': self.data[self.cont_cols].values
        }


@dataclass
class DataSplit:
    """Container for a data split (train/val/test)."""
    X: TabularData
    y: pd.DataFrame
    feature_scaler: Optional[Scaler] = None
    target_scaler: Optional[Scaler] = None


@dataclass
class DataBundle:
    """Container for all dataset splits and metadata."""
    pretraining: Dict[str, DataSplit]
    finetuning: Dict[str, DataSplit]
    feature_scaler: Scaler
    target_scaler: Scaler
    cat_cardinalities: Dict[str, int]
    
    def __post_init__(self):
        """Validate the data bundle after initialization."""
        # Validate split names
        required_splits = {'train', 'val', 'test'}
        for split_dict in [self.pretraining, self.finetuning]:
            missing_splits = required_splits - set(split_dict.keys())
            if missing_splits:
                raise ValueError(f"Missing required splits: {missing_splits}")
        
        # Validate categorical feature cardinalities
        for split_dict in [self.pretraining, self.finetuning]:
            for split in split_dict.values():
                for col in split.X.cat_cols:
                    if col not in self.cat_cardinalities:
                        raise ValueError(f"Missing cardinality for categorical feature: {col}")


@dataclass
class ModelCheckpoint:
    """Container for model checkpoint data."""
    epoch: int
    weights: Dict[str, np.ndarray]
    optimizer_state: Dict[str, Any]
    metrics: Dict[str, float]
    hyperparameters: Dict[str, Any]
    timestamp: str
    
    def save(self, path: PathLike) -> None:
        """Save checkpoint to disk."""
        path = Path(path)
        np.savez(
            path,
            epoch=self.epoch,
            weights=self.weights,
            optimizer_state=self.optimizer_state,
            metrics=self.metrics,
            hyperparameters=self.hyperparameters,
            timestamp=self.timestamp
        )
    
    @classmethod
    def load(cls, path: PathLike) -> 'ModelCheckpoint':
        """Load checkpoint from disk."""
        path = Path(path)
        data = np.load(path, allow_pickle=True)
        return cls(
            epoch=int(data['epoch']),
            weights=data['weights'].item(),
            optimizer_state=data['optimizer_state'].item(),
            metrics=data['metrics'].item(),
            hyperparameters=data['hyperparameters'].item(),
            timestamp=str(data['timestamp'])
        )


@dataclass
class TrainingMetrics:
    """Container for training metrics."""
    loss: float
    val_loss: float
    metrics: Dict[str, float]
    val_metrics: Dict[str, float]
    learning_rate: float
    epoch: int
    step: int
    timestamp: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            'loss': self.loss,
            'val_loss': self.val_loss,
            'metrics': self.metrics,
            'val_metrics': self.val_metrics,
            'learning_rate': self.learning_rate,
            'epoch': self.epoch,
            'step': self.step,
            'timestamp': self.timestamp
        } 