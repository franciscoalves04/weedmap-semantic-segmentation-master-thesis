# train.py

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from pathlib import Path
import csv

from monai.losses import GeneralizedDiceLoss

from dataset import WeedMapDataset
from model import ResUNetA_d6

def train_model():
    # CONFIGURATION 
    selected_bands = ["R", "G", "B"]
    band_string = "_".join(selected_bands)
    
    num_epochs = 75
    batch_size = 8
    learning_rate = 1e-4
    
    # Paths setup
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    data_RedEdge = project_root / "data" / "Tiles" / "RedEdge"

    # Isolate outputs per band combination to avoid overwriting
    exp_dir = project_root / "experiments" / band_string
    ckpt_dir = exp_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    csv_path = exp_dir / f"training_log_{band_string}.csv"

    # Select device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Bands: {band_string}")

    # DATA LOADING
    dataset_000 = WeedMapDataset(data_dir=data_RedEdge / "000", bands=selected_bands)
    dataset_001 = WeedMapDataset(data_dir=data_RedEdge / "001", bands=selected_bands)
    dataset_002 = WeedMapDataset(data_dir=data_RedEdge / "002", bands=selected_bands)
    dataset_003 = WeedMapDataset(data_dir=data_RedEdge / "003", bands=selected_bands)
    dataset_004 = WeedMapDataset(data_dir=data_RedEdge / "004", bands=selected_bands)

    # Combine training folds (prevent data leakage) & isolate validation
    train_data = ConcatDataset([dataset_000, dataset_001, dataset_002])
    val_data = dataset_004

    # DataLoaders (drop_last=True added to prevent batch_size=1 errors in BatchNorm at final layer)
    train_dataloader = DataLoader(train_data, batch_size=batch_size, shuffle=True, drop_last=True)
    val_dataloader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

    # --- MODEL, LOSS and OPTIMIZER ---
    model = ResUNetA_d6(in_channels=len(selected_bands), num_classes=3).to(device)
    
    # MONAI Generalized Dice Loss:
    # softmax=True applies softmax to model raw logits
    # to_onehot_y=True automatically converts integer masks to one-hot encoding
    criterion = GeneralizedDiceLoss(softmax=True, to_onehot_y=True)
    
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    # Initialize CSV log file
    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Epoch", "Train_Loss", "Val_Loss"])

    print("Starting training loop with MONAI Generalized Dice Loss...")
    for epoch in range(1, num_epochs + 1):
        
        # TRAINING PHASE
        model.train()
        train_loss = 0.0
        
        for images, masks in train_dataloader:
            images, masks = images.to(device), masks.to(device)
            
            # MONAI expects targets with channel dimension [B, 1, H, W]
            masks = masks.unsqueeze(1)
            
            optimizer.zero_grad()       # Clear gradients
            outputs = model(images)     # Forward pass (raw logits)
            loss = criterion(outputs, masks) # Compute GDL loss
            loss.backward()             # Backward pass (gradients)
            optimizer.step()            # Update weights

            train_loss += loss.item() * images.size(0)

        epoch_train_loss = train_loss / len(train_dataloader.dataset)

        # VALIDATION PHASE
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad(): # Disable gradients for validation
            for images, masks in val_dataloader:
                images, masks = images.to(device), masks.to(device)
                masks = masks.unsqueeze(1)
                
                outputs = model(images)
                loss = criterion(outputs, masks)
                
                val_loss += loss.item() * images.size(0)

        epoch_val_loss = val_loss / len(val_dataloader.dataset)

        print(f"Epoch [{epoch}/{num_epochs}] | Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f}")

        # Save metrics to CSV
        with open(csv_path, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, epoch_train_loss, epoch_val_loss])

        # Save snapshot every 5 epochs starting from epoch 40
        if epoch >= 40 and epoch % 5 == 0:
            ckpt_name = ckpt_dir / f"model_epoch_{epoch}.pth"
            torch.save(model.state_dict(), ckpt_name)
            print(f"-> Saved checkpoint: {ckpt_name.name}")

    print(f"Training finished! Results saved in: {exp_dir}")

if __name__ == "__main__":
    train_model()