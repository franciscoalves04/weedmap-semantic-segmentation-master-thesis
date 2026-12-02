import streamlit as st
import torch
import numpy as np
import cv2
from pathlib import Path
from torchmetrics.classification import JaccardIndex, MulticlassF1Score, MulticlassAveragePrecision

from dataset import WeedMapDataset
from model import ResUNetA_d6

# Page configuration
st.set_page_config(page_title="Weed Segmentation Prototype", layout="wide")

st.title("Weed Segmentation Model Prototype")
st.markdown("Interactive prototype to evaluate model predictions, metrics, and error distributions.")

# Set up directory paths
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent if script_dir.name == "src" else script_dir
data_dir = project_root / "data" / "Tiles" / "RedEdge" / "003"
exp_root = project_root / "experiments"

# Sidebar setup for configuration
st.sidebar.header("Configuration")

# Select band combination
band_option = st.sidebar.selectbox(
    "Select Band Combination:",
    ["R_G_B", "NIR_R_G"]
)
selected_bands = band_option.split("_")

# Select checkpoint file
ckpt_dir = exp_root / band_option / "checkpoints"
available_ckpts = sorted(list(ckpt_dir.glob("*.pth"))) if ckpt_dir.exists() else []

if not available_ckpts:
    st.sidebar.error(f"No checkpoint found in: {ckpt_dir}")
    selected_ckpt = None
else:
    selected_ckpt = st.sidebar.selectbox(
        "Select Model Checkpoint:",
        available_ckpts,
        format_func=lambda x: x.name
    )

# Load dataset
try:
    dataset = WeedMapDataset(data_dir=data_dir, bands=selected_bands)
except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

# Select image frame from dataset
st.sidebar.header("Image Selection")
file_names = [f.name for f in dataset.gt_files]
selected_file = st.sidebar.selectbox("Select Image Frame:", file_names)

image_index = file_names.index(selected_file)
image_tensor, mask_tensor = dataset[image_index] # Shape: [C, H, W], [H, W]

# Display individual input channels
st.subheader(f"Input Channels Breakdown for: {selected_file}")
channel_cols = st.columns(len(selected_bands))

img_np = image_tensor.numpy().transpose(1, 2, 0) # Shape: [H, W, C]

for idx, band_name in enumerate(selected_bands):
    with channel_cols[idx]:
        single_channel = img_np[:, :, idx]
        # Normalize float values [0, 1] to uint8 [0, 255] for visualization
        channel_uint8 = np.clip(single_channel * 255, 0, 255).astype(np.uint8)
        st.image(channel_uint8, caption=f"Channel: {band_name}", width="stretch")

st.markdown("---")

# Run prediction button
if st.button("Predict Ground Truth", type="primary"):
    if not selected_ckpt:
        st.error("Please provide a valid model checkpoint before predicting.")
        st.stop()
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model with caching
    @st.cache_resource
    def load_model(ckpt_p, in_ch):
        m = ResUNetA_d6(in_channels=in_ch, num_classes=3).to(device)
        m.load_state_dict(torch.load(ckpt_p, map_location=device))
        m.eval()
        return m

    model = load_model(selected_ckpt, len(selected_bands))

    # Perform inference
    with torch.no_grad():
        input_batch = image_tensor.unsqueeze(0).to(device)
        output = model(input_batch)
        probs = torch.softmax(output, dim=1)
        pred_mask = torch.argmax(probs, dim=1).squeeze(0).cpu().numpy()

    gt_mask = mask_tensor.numpy()

    # Convert class indices to RGB color masks for visualization
    def mask_to_color_rgb(m):
        c_mask = np.zeros((m.shape[0], m.shape[1], 3), dtype=np.uint8)
        c_mask[m == 0] = [0, 0, 0]       # Background -> Black
        c_mask[m == 1] = [0, 255, 0]     # Crop -> Green
        c_mask[m == 2] = [255, 0, 0]     # Weed -> Red
        return c_mask

    gt_color = mask_to_color_rgb(gt_mask)
    pred_color = mask_to_color_rgb(pred_mask)

    # Compute evaluation metrics using torchmetrics
    metric_iou = JaccardIndex(task="multiclass", num_classes=3, average=None).to(device)
    metric_f1 = MulticlassF1Score(num_classes=3, average=None).to(device)
    metric_ap = MulticlassAveragePrecision(num_classes=3, average=None).to(device)

    p_tensor = torch.from_numpy(pred_mask).unsqueeze(0).to(device)
    t_tensor = torch.from_numpy(gt_mask).unsqueeze(0).long().to(device)
    prob_tensor = probs.to(device)

    metric_iou.update(p_tensor, t_tensor)
    metric_f1.update(p_tensor, t_tensor)
    metric_ap.update(prob_tensor, t_tensor)

    iou_res = metric_iou.compute()
    f1_res = metric_f1.compute()
    ap_res = metric_ap.compute()

    class_names = ["Background", "Crop", "Weed"]

    # Display metrics per class
    st.subheader("Evaluation Results and Metrics")
    metric_cols = st.columns(3)
    
    for idx, c_name in enumerate(class_names):
        with metric_cols[idx]:
            st.markdown(f"### Class: {c_name}")
            st.write(f"**IoU:** `{iou_res[idx].item():.4f}`")
            st.write(f"**F1/Dice:** `{f1_res[idx].item():.4f}`")
            st.write(f"**PR-AUC (AP):** `{ap_res[idx].item():.4f}`")

    st.markdown("---")

    # Generate error map:
    # Correct pixels -> Dark grey
    # Incorrect pixels -> Colored based on the ground truth class error (Black for Background, Red for Weed, Green for Crop)
    error_map = np.zeros((gt_mask.shape[0], gt_mask.shape[1], 3), dtype=np.uint8)
    correct_px = (gt_mask == pred_mask)
    incorrect_px = ~correct_px

    error_map[correct_px] = [40, 40, 40]                         # Correct predictions -> Dark Grey
    error_map[incorrect_px & (gt_mask == 2)] = [255, 0, 0]       # Weed error -> Red
    error_map[incorrect_px & (gt_mask == 1)] = [0, 255, 0]       # Crop error -> Green
    error_map[incorrect_px & (gt_mask == 0)] = [0, 0, 0]         # Background error -> Black

    # Display final comparison images
    col_res1, col_res2, col_res3 = st.columns(3)
    with col_res1:
        st.image(gt_color, caption="Real Ground Truth", width="stretch")
    with col_res2:
        st.image(pred_color, caption="Model Prediction", width="stretch")
    with col_res3:
        st.image(error_map, caption="Error Map (Black: Background Error | Red: Weed Error | Green: Crop Error)", width="stretch")