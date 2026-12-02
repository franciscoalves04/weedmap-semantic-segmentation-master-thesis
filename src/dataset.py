from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

def rgb_to_mask(mask_rgb):
    """
    Class0 (background) = (0, 0, 0)
    Class1 (Crop) = (0, 255, 0)
    Class2 (Weed) = (255, 0, 0)
    """
    # Matriz of 0, size (height, width) not (height, width, channels)
    mask_idx = np.zeros(mask_rgb.shape[:2], dtype=np.uint8) 


    # vectorization of mask_rgb
    # Example: ([0,0,0] == [0,0,0]).all(axis=2) -> [True, True, True] -> .all(axis=2) -> True
    bg = (mask_rgb == [0,0,0]).all(axis=2)  
    mask_idx[bg] = 0

    crop = (mask_rgb == [0,255,0]).all(axis=2)
    mask_idx[crop]=1

    weed = (mask_rgb == [255,0,0]).all(axis=2)
    mask_idx[weed]=2

    return mask_idx


script_dir = Path(__file__).resolve().parent

project_root = script_dir.parent

data_dir = project_root / "data" / "Tiles" / "RedEdge" / "000"

gt_dir = data_dir / "groundtruth"



gt_files = list(gt_dir.glob("*_GroundTruth_color.png"))

for gt_path in gt_files:

    file_name = gt_path.name # from windowpath (...) to ()...
    parts = file_name.split("_")
    frame_id = parts[1]  # framexxxx
    spectral_name = frame_id + ".png"
    spectraldir = data_dir/ "tile" / "B" / spectral_name

    class WeedMapDataset(Dataset):
        def __init__(self, data_dir, bands = None):
            
            self.data_dir = Path(data_dir)
            self.bands = bands

            # Folder of ground truth images
            gt_dir = self.data_dir / "groundtruth" 

            #List of ground truth files
            self.gt_files = list(gt_dir.glob("*_GroundTruth_color.png"))

            # Check if there are any ground truth files
            if len(self.gt_files) == 0:
                raise ValueError(f"No ground truth files found in {gt_dir}")

        def __len__(self):
            return len(self.gt_files) # total number of samples

        def __getitem__(self, idx):
            # Identify the frame ID from the ground truth file name
            gt_path = self.gt_files[idx]
            file_name = gt_path.name
            parts = file_name.split("_") #eg: "000_frame0008_GroundThruth_color.png" -> "000, frame0008, GroundTruth, color.png"
            frame_id = parts[1] # framexxxx
            
            # RGB/CIR are native 3-channel images
            # Single bands use redundant channels, so we use IMREAD_GRAYSCALE for a pure 1-channel array
            band_images = []
            for band in self.bands:
                band_path = self.data_dir / "tile" / band / f"{frame_id}.png"

                # Load images as rgb 
                if band.lower() in ["rgb", "cir"]:
                    img_bgr = cv2.imread(str(band_path))
                    img_band = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

                else:
                    img_band = cv2.imread(str(band_path), cv2.IMREAD_GRAYSCALE)
                if img_band is None:
                    raise FileNotFoundError(f"Band image not found: {band_path}")
                band_images.append(img_band)

            #Stack into a single numpy array with shape (height, width, num_bands)
            image_np = np.stack(band_images, axis=-1)

            # Load and convert the ground truth mask to class indeces (0,1,2)
            gt_image_bgr = cv2.imread(str(gt_path))
            gt_image_rgb = cv2.cvtColor(gt_image_bgr, cv2.COLOR_BGR2RGB)
            mask_np = rgb_to_mask(gt_image_rgb)

            # Resize images to a fixed power of 2 size (512x512) to prevent tensor dimension mismatches
            image_np = cv2.resize(image_np, (512, 512), interpolation=cv2.INTER_LINEAR)
            mask_np = cv2.resize(mask_np, (512, 512), interpolation=cv2.INTER_NEAREST)

            # Normalize pixel values to [0, 1] range
            image_np = image_np.astype(np.float32) / 255.0

            # Convert numpy arrays to torch tensors
            image_tensor = torch.from_numpy(image_np).float().permute(2, 0, 1) #(C, H, W) -> (C, H, W) 
            mask_tensor = torch.from_numpy(mask_np).long() # Convert to type long for loss functions like CrossEntropyLoss. Same as torch.int64

            return image_tensor, mask_tensor