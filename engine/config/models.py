"""Pydantic models for configuration management."""

from typing import List, Tuple, Dict, Union, Optional
from pathlib import Path
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
import os


class DatabaseConfig(BaseModel):
    """Database configuration for Optuna storage."""
    dialect: str = Field(default="postgresql", validation_alias="OPTUNA_DB_DIALECT")
    driver: str = Field(default="psycopg2", validation_alias="OPTUNA_DB_DRIVER")
    username: str = Field(default="optuna_user", validation_alias="OPTUNA_DB_USERNAME")
    password: str = Field(default="optuna_password", validation_alias="OPTUNA_DB_PASSWORD")
    host: str = Field(default="localhost", validation_alias="OPTUNA_DB_HOST")
    port: str = Field(default="5432", validation_alias="OPTUNA_DB_PORT")
    database: str = Field(default="optuna_db", validation_alias="OPTUNA_DB_NAME")

    def get_url(self) -> str:
        """Generate SQLAlchemy URL."""
        if self.dialect == "sqlite":
            return f"sqlite:///{self.database}"
        return f"{self.dialect}+{self.driver}://{self.username}:{self.password}@{self.host}:{self.port}/{self.database}"

    def get_safe_url(self) -> str:
        """Generate a safe SQLAlchemy URL for logging, with the password redacted."""
        if self.dialect == "sqlite":
            return f"sqlite:///{self.database}"
        return f"{self.dialect}+{self.driver}://{self.username}:***@{self.host}:{self.port}/{self.database}"


class PathConfig(BaseModel):
    """Path configuration for the project."""
    root_dir: Path = Path(os.getcwd())
    engine_dir: Optional[Path] = None
    logs_dir: Optional[Path] = None
    artifacts_dir: Optional[Path] = None
    data_dir: Optional[Path] = None
    processed_data_dir: Optional[Path] = None
    extra_features_dir: Optional[Path] = None

    @model_validator(mode='after')
    def set_derived_paths(self) -> 'PathConfig':
        """Set derived paths based on root_dir."""
        self.engine_dir = self.root_dir / "engine"
        self.logs_dir = self.root_dir / "logs"
        self.artifacts_dir = self.root_dir / "artifacts"
        self.data_dir = self.engine_dir / "assets/raw_data"
        self.processed_data_dir = self.root_dir / "processed_data"
        self.extra_features_dir = self.data_dir / "extra_features"
        return self

    def create_directories(self):
        """Create all configured directories."""
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(exist_ok=True)
        self.artifacts_dir.mkdir(exist_ok=True)


class DataConfig(BaseModel):
    """Configuration for data files and columns."""
    onemetal_file: Optional[Path] = None
    bimetal_file: Optional[Path] = None
    periodic_table_file: Optional[Path] = None
    onemetal_enriched_file: Optional[Path] = None
    bimetal_enriched_file: Optional[Path] = None
    
    base_feature_cols: List[str] = [
        'atomic_number_1', 'atomic_number_2',
        'n_atoms_1', 'n_atoms_2', 'coe_1', 'coe_2'
    ]
    target_cols: List[str] = ['energy_1', 'energy_2']
    pred_cols: List[str] = ['pred_1', 'pred_2']
    base_cat_cols: List[str] = ['atomic_number_1', 'atomic_number_2']
    # Optional chemistry grouping columns for group-aware splits
    alloy_element_cols: Optional[Tuple[str, str]] = ('atomic_number_1', 'atomic_number_2')
    base_cont_cols: List[str] = ['n_atoms_1', 'n_atoms_2', 'coe_1', 'coe_2']
    
    @model_validator(mode='after')
    def set_file_paths(self, info) -> 'DataConfig':
        """Set file paths based on PathConfig."""
        # This validator is tricky because it depends on another model.
        # It's better to construct file paths at a higher level,
        # but for now, we'll make it work like this.
        # A cleaner way would be to pass PathConfig in.
        path_config = PathConfig()
        
        self.onemetal_file = path_config.data_dir / "DATA_SYS_ONEMETAL.csv"
        self.bimetal_file = path_config.data_dir / "DATA_SYS_BIMETAL_MATCHED.csv"
        self.periodic_table_file = path_config.extra_features_dir / "periodic_table.csv"
        self.onemetal_enriched_file = path_config.processed_data_dir / "onemetal_enriched.csv"
        self.bimetal_enriched_file = path_config.processed_data_dir / "bimetal_enriched.csv"
        return self


class PeriodicTableConfig(BaseModel):
    """Configuration for periodic table properties."""
    properties_to_use: List[str] = [
        'AtomicMass', 'AtomicRadius', 'Electronegativity', 'IonizationEnergy',
        'ElectronAffinity', 'OxidationStates', 'StandardState', 'GroupBlock',
        'MeltingPoint', 'BoilingPoint', 'Density', 'ElectronConfiguration'
    ]
    numeric_props: List[str] = [
        'AtomicMass', 'AtomicRadius', 'Electronegativity', 'IonizationEnergy',
        'ElectronAffinity', 'MeltingPoint', 'BoilingPoint', 'Density'
    ]
    cat_props: List[str] = [
        'OxidationStates', 'StandardState', 'GroupBlock', 'ElectronConfiguration'
    ]
    electron_config_features: List[str] = [
        'core_n_electron', '3d', '4s', '4d', '4f', '5s', '5d', '6s'
    ]


class ModelConfig(BaseModel):
    """Configuration for model training."""
    bimetal_test_size: float = 0.17
    cv_folds: int = 5
    alpha: float = 0.1
    model_name: str = "ModelOptimization"
    log_level: str = "DEBUG"


class OptunaHPConfig(BaseModel):
    """Configuration for Optuna hyperparameter search."""
    cat_embedding_dim: Tuple[int, ...] = (16, 32, 64, 128)
    n_heads: Tuple[int, ...] = (2, 4, 8, 16)
    n_blocks: Dict[str, int] = {"min": 2, "max": 6, "type": "int"}
    d_ff: Tuple[int, ...] = (64, 128, 256, 512)
    dropout_rate: Dict[str, float] = {"min": 0.0, "max": 0.5}
    transformer_activation: Tuple[str, ...] = ("relu", "gelu", "swish")
    mlp_hidden_factors: Tuple[Tuple[int, ...], ...] = ((2, 1), (4, 2))
    mlp_activation: Tuple[str, ...] = ("relu", "gelu", "swish", "tanh")
    learning_rate: Dict[str, Union[float, bool]] = {"min": 1e-4, "max": 1e-2, "log": True}
    batch_size: Tuple[int, ...] = (32, 64)
    weight_decay: Dict[str, Union[float, bool]] = {"min": 1e-5, "max": 1e-2, "log": True}
    loss_function: Tuple[str, ...] = ("mse", "huber", "mae")


class PretrainHPConfig(BaseModel):
    """Configuration for pre-training hyperparameters."""
    cat_embedding_dim: int = 32
    n_heads: int = 4
    n_blocks: int = 3
    d_ff: int = 128
    dropout_rate: float = 0.2
    transformer_activation: str = "relu"
    mlp_hidden_factors: Tuple[int, ...] = (2, 1)
    mlp_activation: str = "relu"
    learning_rate: float = 1e-3
    batch_size: int = 64
    weight_decay: float = 1e-4
    loss_function: str = "mse"


class FinetuneHPConfig(BaseModel):
    """Configuration for fine-tuning hyperparameters."""
    learning_rate: float = 1e-4
    dropout_rate: float = 0.1
    batch_size: int = 32
    epochs: int = 50


class DaskConfig(BaseModel):
    """Configuration for Dask cluster."""
    scheduler_host: str = "127.0.0.1"
    scheduler_port: int = 8786
    dashboard_port: int = 8787
    n_workers: int = 1
    threads_per_worker: int = 1
    memory_limit: str = "4GB"  # 0 means no limit

    def get_scheduler_address(self) -> str:
        """Get the full scheduler address."""
        return f"tcp://{self.scheduler_host}:{self.scheduler_port}"

    def get_dashboard_address(self) -> str:
        """Get the dashboard address string."""
        return f":{self.dashboard_port}"


class Settings(BaseSettings):
    """Global settings combining all configuration models."""
    paths: PathConfig = Field(default_factory=PathConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    periodic_table: PeriodicTableConfig = Field(default_factory=PeriodicTableConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    optuna_hp: OptunaHPConfig = Field(default_factory=OptunaHPConfig)
    pretrain_hp: PretrainHPConfig = Field(default_factory=PretrainHPConfig)
    finetune_hp: FinetuneHPConfig = Field(default_factory=FinetuneHPConfig)
    dask: DaskConfig = Field(default_factory=DaskConfig)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False
    )


# Create global settings instance
settings = Settings()