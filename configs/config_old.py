"""
Configuration for Sign Language Translation Project
Centralized config management using dataclasses
"""

from dataclasses import dataclass
from pathlib import Path
import torch

@dataclass
class PathConfig:
    """File paths configuration"""
    # Root directory
    ROOT_DIR: Path = Path(__file__).parent.parent
    
    # Data directories
    DATA_DIR: Path = ROOT_DIR / "data"
    RAW_DATA_DIR: Path = DATA_DIR / "raw"
    PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
    AUGMENTED_DATA_DIR: Path = DATA_DIR / "augmented"
    
    # Model directories
    MODEL_DIR: Path = ROOT_DIR / "models"
    CHECKPOINT_DIR: Path = MODEL_DIR / "checkpoints"
    PRETRAINED_DIR: Path = MODEL_DIR / "pretrained"
    
    # Results directories
    RESULTS_DIR: Path = ROOT_DIR / "results"
    METRICS_DIR: Path = RESULTS_DIR / "metrics"
    VIZ_DIR: Path = RESULTS_DIR / "visualizations"
    
    # Logs
    LOG_DIR: Path = ROOT_DIR / "logs"
    TENSORBOARD_DIR: Path = LOG_DIR / "tensorboard"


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
    STGCN_CHANNELS: list = None  # [64, 128, 256]
    STGCN_LAYERS: int = 3
    TEMPORAL_KERNELS: list = None  # [3, 9, 27] for multi-scale
    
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
    
    def __post_init__(self):
        if self.STGCN_CHANNELS is None:
            self.STGCN_CHANNELS = [64, 128, 256]
        if self.TEMPORAL_KERNELS is None:
            self.TEMPORAL_KERNELS = [3, 9, 27]


@dataclass
class TrainingConfig:
    """Training hyperparameters"""
    # Optimization
    BATCH_SIZE: int = 16
    LEARNING_RATE: float = 1e-4
    WEIGHT_DECAY: float = 1e-4
    GRAD_CLIP: float = 1.0
    NUM_EPOCHS: int = 50
    
    # Learning rate schedule
    WARMUP_STEPS: int = 1000
    LR_SCHEDULER: str = "cosine"  # cosine, step, exponential
    MIN_LR: float = 1e-6
    
    # Loss weights
    GLOSS_LOSS_WEIGHT: float = 0.7
    GRAMMAR_LOSS_WEIGHT: float = 0.3
    
    # Early stopping
    PATIENCE: int = 10
    MIN_DELTA: float = 0.001
    
    # Data split
    TRAIN_RATIO: float = 0.7
    VAL_RATIO: float = 0.15
    TEST_RATIO: float = 0.15
    
    # Device
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_WORKERS: int = 4
    PIN_MEMORY: bool = True


@dataclass
class AugmentationConfig:
    """Data augmentation parameters"""
    # Temporal augmentation
    SPEED_RANGE: tuple = (0.8, 1.2)
    SPEED_PROB: float = 0.5
    
    # Spatial augmentation
    HORIZONTAL_FLIP_PROB: float = 0.5
    ROTATION_RANGE: tuple = (-5, 5)  # degrees
    TRANSLATION_RANGE: float = 0.1  # 10% of frame size
    
    # Noise augmentation
    GAUSSIAN_NOISE_STD: float = 0.01
    LANDMARK_DROPOUT_PROB: float = 0.05
    NOISE_PROB: float = 0.3


@dataclass
class Config:
    """Main configuration class"""
    paths: PathConfig = PathConfig()
    data: DataConfig = DataConfig()
    model: ModelConfig = ModelConfig()
    training: TrainingConfig = TrainingConfig()
    augmentation: AugmentationConfig = AugmentationConfig()
    
    # Project metadata
    PROJECT_NAME: str = "sign-language-translation"
    VERSION: str = "1.0.0"
    SEED: int = 42


# Global config instance
config = Config()


if __name__ == "__main__":
    print("Configuration loaded successfully!")
    print(f"Project: {config.PROJECT_NAME}")
    print(f"Device: {config.training.DEVICE}")
    print(f"Data directory: {config.paths.DATA_DIR}")
