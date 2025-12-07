"""
Configuration for Sign Language Translation Project
Centralized config management using dataclasses
"""

from dataclasses import dataclass, field
from pathlib import Path
import torch

@dataclass
class PathConfig:
    """File paths configuration"""
    # Root directory (use default_factory for mutable defaults)
    ROOT_DIR: Path = field(default_factory=lambda: Path(__file__).parent.parent)
    
    # Data directories
    DATA_DIR: Path = field(default_factory=lambda: Path(__file__).parent.parent / "data")
    RAW_DATA_DIR: Path = field(default_factory=lambda: Path(__file__).parent.parent / "data" / "raw")
    PROCESSED_DATA_DIR: Path = field(default_factory=lambda: Path(__file__).parent.parent / "data" / "processed")
    AUGMENTED_DATA_DIR: Path = field(default_factory=lambda: Path(__file__).parent.parent / "data" / "augmented")
    
    # Model directories
    MODEL_DIR: Path = field(default_factory=lambda: Path(__file__).parent.parent / "models")
    CHECKPOINT_DIR: Path = field(default_factory=lambda: Path(__file__).parent.parent / "models" / "checkpoints")
    PRETRAINED_DIR: Path = field(default_factory=lambda: Path(__file__).parent.parent / "models" / "pretrained")
    
    # Results directories
    RESULTS_DIR: Path = field(default_factory=lambda: Path(__file__).parent.parent / "results")
    METRICS_DIR: Path = field(default_factory=lambda: Path(__file__).parent.parent / "results" / "metrics")
    VIZ_DIR: Path = field(default_factory=lambda: Path(__file__).parent.parent / "results" / "visualizations")
    
    # Logs
    LOG_DIR: Path = field(default_factory=lambda: Path(__file__).parent.parent / "logs")
    TENSORBOARD_DIR: Path = field(default_factory=lambda: Path(__file__).parent.parent / "logs" / "tensorboard")


@dataclass
class DataConfig:
    """Dataset configuration"""
    # ISL-CSLTR dataset
    DATASET_NAME: str = "isl-csltr"
    NUM_VIDEOS: int = 700
    NUM_SIGNERS: int = 7
    NUM_SENTENCES: int = 100
    
    # Video properties
    FPS: int = 30
    FRAME_HEIGHT: int = 480
    FRAME_WIDTH: int = 640
    
    # Landmark properties
    NUM_HAND_LANDMARKS: int = 21
    NUM_POSE_LANDMARKS: int = 33
    NUM_FACE_LANDMARKS: int = 30  # Selected from 468
    TOTAL_LANDMARKS: int = 115  # 42 (hands) + 30 (face) + 33 (pose)
    
    # Sequence properties
    MAX_SEQUENCE_LENGTH: int = 300
    MIN_SEQUENCE_LENGTH: int = 30
    WINDOW_SIZE: int = 64
    OVERLAP: int = 32


@dataclass
class ModelConfig:
    """Model architecture configuration"""
    # ST-GCN parameters
    STGCN_CHANNELS: list = field(default_factory=lambda: [64, 128, 256])
    STGCN_LAYERS: int = 3
    TEMPORAL_KERNELS: list = field(default_factory=lambda: [3, 9, 27])  # Multi-scale
    
    # Grammar branch
    GRAMMAR_HIDDEN_DIM: int = 64
    GRAMMAR_OUTPUT_DIM: int = 128
    NUM_GRAMMAR_CLASSES: int = 5  # NEUTRAL, QUESTION, NEGATION, EMPHASIS, TOPIC
    
    # Transformer
    TRANSFORMER_LAYERS: int = 6
    TRANSFORMER_HEADS: int = 8
    TRANSFORMER_DIM: int = 512
    TRANSFORMER_FFN_DIM: int = 2048
    DROPOUT: float = 0.1
    
    # Vocabulary
    GLOSS_VOCAB_SIZE: int = 2000
    MAX_TEXT_LENGTH: int = 50


@dataclass
class TrainingConfig:
    """Training hyperparameters"""
    # Optimization
    BATCH_SIZE: int = 16
    LEARNING_RATE: float = 1e-4
    WEIGHT_DECAY: float = 1e-5
    NUM_EPOCHS: int = 100
    
    # Scheduler
    SCHEDULER: str = "cosine"  # Options: "cosine", "step", "plateau"
    WARMUP_EPOCHS: int = 5
    MIN_LR: float = 1e-6
    
    # Early stopping
    PATIENCE: int = 15
    MIN_DELTA: float = 0.001
    
    # Device
    DEVICE: str = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    NUM_WORKERS: int = 4
    PIN_MEMORY: bool = True


@dataclass
class AugmentationConfig:
    """Data augmentation configuration"""
    # Spatial augmentations
    RANDOM_ROTATION: float = 10.0  # degrees
    RANDOM_SCALE: tuple = field(default_factory=lambda: (0.9, 1.1))
    RANDOM_TRANSLATION: float = 0.1  # fraction
    RANDOM_FLIP: float = 0.5  # probability
    
    # Temporal augmentations
    RANDOM_SPEED: tuple = field(default_factory=lambda: (0.8, 1.2))
    TEMPORAL_CROP: bool = True
    FRAME_DROPOUT: float = 0.1
    
    # Landmark noise
    GAUSSIAN_NOISE_STD: float = 0.01
    LANDMARK_DROPOUT: float = 0.1
    
    # Augmentation probability
    AUG_PROBABILITY: float = 0.7


@dataclass
class Config:
    """Main configuration class"""
    # Project metadata
    PROJECT_NAME: str = "Sign-Language-Translation"
    VERSION: str = "1.0.0"
    DESCRIPTION: str = "Indian Sign Language to English Translation using Holo-ST-GCN-Transformer"
    
    # Sub-configurations
    paths: PathConfig = field(default_factory=PathConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)


# Create global config instance
config = Config()
