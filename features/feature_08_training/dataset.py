"""
PyTorch Dataset for Sign Language Recognition
Loads augmented feature files and prepares batches for training
"""

import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

# Add project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


class SignLanguageDataset(Dataset):
    """
    PyTorch Dataset for loading sign language features
    
    Returns:
        features: (C, T, V) tensor - Combined features
        label: int - Sentence class index
        length: int - Original sequence length (before padding)
    """
    
    def __init__(self, split='train', max_length=None):
        """
        Args:
            split: 'train', 'val', or 'test'
            max_length: Maximum sequence length (for padding/truncation)
        """
        self.split = split
        self.max_length = max_length or 150  # Default max length
        
        # Load split file
        split_file = project_root / "data" / "splits" / f"{split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")
        
        with open(split_file) as f:
            self.file_paths = [line.strip() for line in f if line.strip()]
        
        # Load sentence labels
        sentences_file = project_root / "results" / "feature_02_exploration" / "sentence_list.txt"
        with open(sentences_file) as f:
            self.sentences = [line.strip() for line in f if line.strip()]
        
        self.sentence_to_idx = {s: i for i, s in enumerate(self.sentences)}
        
        print(f"📂 {split.upper()} Dataset: {len(self.file_paths)} samples")
    
    def __len__(self):
        return len(self.file_paths)
    
    def __getitem__(self, idx):
        """Load and prepare one sample"""
        file_path = self.file_paths[idx]
        
        # Load features
        data = np.load(file_path)
        
        # Extract features
        landmarks = data['landmarks'][:, :, :3]  # (T, 115, 3) - x,y,z only
        velocity = data['velocity']  # (T-1, 115, 3)
        acceleration = data['acceleration']  # (T-2, 115, 3)
        distances = data['distances']  # (T, 6)
        angles = data['angles']  # (T, 10)
        
        T = landmarks.shape[0]
        
        # Pad velocity and acceleration to same length as landmarks
        velocity_padded = np.pad(velocity, ((0, 1), (0, 0), (0, 0)), mode='edge')
        accel_padded = np.pad(acceleration, ((0, 2), (0, 0), (0, 0)), mode='edge')
        
        # Create feature tensor: (5, T, 115)
        # We'll use simplified features: x, y, z, vx, vy per landmark
        features = np.zeros((5, T, 115), dtype=np.float32)
        features[0, :, :] = landmarks[:, :, 0]  # X positions
        features[1, :, :] = landmarks[:, :, 1]  # Y positions
        features[2, :, :] = landmarks[:, :, 2]  # Z positions
        features[3, :, :] = velocity_padded[:, :, 0]  # VX
        features[4, :, :] = velocity_padded[:, :, 1]  # VY
        
        # Truncate or pad to max_length
        if T > self.max_length:
            features = features[:, :self.max_length, :]
            original_length = self.max_length
        else:
            # Pad with zeros
            pad_length = self.max_length - T
            features = np.pad(features, ((0, 0), (0, pad_length), (0, 0)), mode='constant')
            original_length = T
        
        # Get label from filename
        # Format: "sentence_name_signer_augN.npz"
        filename = Path(file_path).stem
        parts = filename.split('_')
        
        # Remove signer number and aug suffix to get sentence
        if 'aug' in filename:
            # e.g., "he she is my friend_1_aug0" → "he she is my friend"
            sentence = '_'.join(parts[:-2])
        else:
            # e.g., "he she is my friend_1" → "he she is my friend"
            sentence = '_'.join(parts[:-1])
        
        # Get label index
        if sentence in self.sentence_to_idx:
            label = self.sentence_to_idx[sentence]
        else:
            print(f"⚠️  Warning: Unknown sentence '{sentence}' from {filename}")
            label = 0
        
        # Convert to tensors
        features_tensor = torch.FloatTensor(features)
        label_tensor = torch.LongTensor([label])[0]
        length_tensor = torch.LongTensor([original_length])[0]
        
        return features_tensor, label_tensor, length_tensor


def collate_fn(batch):
    """
    Custom collate function to handle variable-length sequences
    
    Args:
        batch: List of (features, label, length) tuples
    
    Returns:
        features: (N, C, T_max, V) tensor - Padded features
        labels: (N,) tensor - Labels
        lengths: (N,) tensor - Original lengths
    """
    features, labels, lengths = zip(*batch)
    
    # Stack (already padded to same length in __getitem__)
    features = torch.stack(features, dim=0)  # (N, C, T, V)
    labels = torch.stack(labels, dim=0)  # (N,)
    lengths = torch.stack(lengths, dim=0)  # (N,)
    
    return features, labels, lengths


def create_data_loaders(batch_size=8, num_workers=2):
    """
    Create train, val, test data loaders
    
    Args:
        batch_size: Batch size for training
        num_workers: Number of worker processes
    
    Returns:
        train_loader, val_loader, test_loader
    """
    print("=" * 80)
    print("📊 Creating Data Loaders")
    print("=" * 80)
    
    # Create datasets
    train_dataset = SignLanguageDataset(split='train')
    val_dataset = SignLanguageDataset(split='val')
    test_dataset = SignLanguageDataset(split='test')
    
    print(f"\n📈 Dataset Sizes:")
    print(f"   Train: {len(train_dataset)} samples")
    print(f"   Val:   {len(val_dataset)} samples")
    print(f"   Test:  {len(test_dataset)} samples")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    print(f"\n✅ Data Loaders Created:")
    print(f"   Batch size: {batch_size}")
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")
    print(f"   Test batches: {len(test_loader)}")
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    print("=" * 80)
    print("🧪 Testing SignLanguageDataset")
    print("=" * 80)
    
    # Test dataset
    print("\n1️⃣  Creating dataset...")
    dataset = SignLanguageDataset(split='train')
    
    print(f"\n2️⃣  Loading sample...")
    features, label, length = dataset[0]
    
    print(f"\n   Features shape: {features.shape}")
    print(f"   Label: {label.item()} ({dataset.sentences[label.item()]})")
    print(f"   Original length: {length.item()}")
    print(f"   Features range: [{features.min():.3f}, {features.max():.3f}]")
    
    # Test data loader
    print(f"\n3️⃣  Creating data loaders...")
    train_loader, val_loader, test_loader = create_data_loaders(batch_size=4)
    
    print(f"\n4️⃣  Loading one batch...")
    features_batch, labels_batch, lengths_batch = next(iter(train_loader))
    
    print(f"\n   Batch features shape: {features_batch.shape}")
    print(f"   Batch labels shape: {labels_batch.shape}")
    print(f"   Batch lengths: {lengths_batch.tolist()}")
    print(f"   Labels in batch: {labels_batch.tolist()}")
    
    print(f"\n✅ Dataset and DataLoader working correctly!")
    print("=" * 80)
