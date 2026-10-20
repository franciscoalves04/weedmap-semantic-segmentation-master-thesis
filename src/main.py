import torch
import torch.nn.functional as F
from dataset import WeedMapDataset
from torch.utils.data import DataLoader, ConcatDataset
from pathlib import Path
import torch.nn as nn

# Define project directory paths
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent
data_RedEdge = project_root / "data" / "Tiles" / "RedEdge"


# Initialize individual datasets for each tile folder using selected spectral bands
dataset_000 = WeedMapDataset(data_dir = data_RedEdge / "000", bands=["NIR", "R", "G"])
dataset_001 = WeedMapDataset(data_dir = data_RedEdge / "001", bands=["NIR", "R", "G"])
dataset_002 = WeedMapDataset(data_dir = data_RedEdge / "002", bands=["NIR", "R", "G"])
dataset_003 = WeedMapDataset(data_dir = data_RedEdge / "003", bands=["NIR", "R", "G"])
dataset_004 = WeedMapDataset(data_dir = data_RedEdge / "004", bands=["NIR", "R", "G"])

# Combine training folders using ConcatDataset to prevent data leakage, keeping val/test isolated
train_data = ConcatDataset([dataset_000, dataset_001, dataset_002])
val_data = dataset_004
test_data = dataset_003

# Create DataLoaders for batching
train_dataloader = DataLoader(train_data,batch_size =16, shuffle = True)
val_dataloader = DataLoader(val_data,batch_size =16, shuffle = False)
test_dataloader = DataLoader(test_data,batch_size = 16, shuffle = False)

# Smoke test: Fetch the first batch to verify tensor dimensions
train_features, train_labels = next(iter(train_dataloader))
print(f"Feature batch shape: {train_features.size()}") # [B, C, H, W]
print(f"Labels batch shape: {train_labels.size()}") # [B, H, W]



