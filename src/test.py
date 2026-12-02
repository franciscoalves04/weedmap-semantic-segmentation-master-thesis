# test.py

import torch
from torch.utils.data import DataLoader
from pathlib import Path
from torchmetrics.classification import JaccardIndex, MulticlassF1Score, MulticlassAveragePrecision

from dataset import WeedMapDataset
from model import ResUNetA_d6

def test_model():
    # Configuration
    selected_bands = ["R", "G", "B"]
    batch_size = 8
    num_classes = 3
    class_names = ["Background", "Crop", "Weed"]
    
    # Paths setup
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    data_dir = project_root / "data" / "Tiles" / "RedEdge" / "003"
    
    # Choose your model checkpoint path here
    ckpt_path = project_root / "experiments" / "R_G_B" / "checkpoints" / "model_epoch_75.pth"
    
    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Loading checkpoint from: {ckpt_path}")

    # Test dataset and dataloader for fold 003
    test_data = WeedMapDataset(data_dir=data_dir, bands=selected_bands)
    test_dataloader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    # Initialize model
    model = ResUNetA_d6(in_channels=len(selected_bands), num_classes=num_classes).to(device)
    
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {ckpt_path}")
        
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # Initialize individual metrics per class (average=None)
    metric_iou = JaccardIndex(task="multiclass", num_classes=num_classes, average=None).to(device)
    metric_f1 = MulticlassF1Score(num_classes=num_classes, average=None).to(device)
    metric_ap = MulticlassAveragePrecision(num_classes=num_classes, average=None).to(device)

    print("Running evaluation on test fold 003...")
    with torch.no_grad():
        for images, masks in test_dataloader:
            images = images.to(device)
            masks = masks.to(device).long()

            outputs = model(images)  # Raw logits [B, num_classes, H, W]
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)

            # Update metrics
            metric_iou.update(preds, masks)
            metric_f1.update(preds, masks)
            metric_ap.update(probs, masks)

    # Compute individual metrics per class
    iou_per_class = metric_iou.compute()
    f1_per_class = metric_f1.compute()
    ap_per_class = metric_ap.compute()

    print("=" * 70)
    print(f"INDIVIDUAL PER-CLASS TEST RESULTS")
    print("=" * 70)
    for idx, name in enumerate(class_names):
        iou_val = iou_per_class[idx].item()
        f1_val = f1_per_class[idx].item()
        ap_val = ap_per_class[idx].item()
        print(f"Class: {name:10s} | IoU: {iou_val:.4f} | F1/Dice: {f1_val:.4f} | PR-AUC (AP): {ap_val:.4f}")
    print("=" * 70)

if __name__ == "__main__":
    test_model()