from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

def rgb_to_mask(mask_rgb):
    """
    Class0 (background) = (0, 0, 0)
    Class1 (Crop) = (0, 255, 0)
    Class2 (Weed) = (0, 0, 255)
    """
    # Matriz of 0, size (height, width) not (height, width, channels)
    mask_idx = np.zeros(mask_rgb.shape[:2], dtype=np.uint8) 


    # vectorization of mask_rgb
    # Example: ([0,0,0] == [0,0,0]).all(axis=2) -> [True, True, True] -> .all(axis=2) -> True
    bg = (mask_rgb == [0,0,0]).all(axis=2)  
    mask_idx[bg] = 0

    crop = (mask_rgb == [0,255,0]).all(axis=2)
    mask_idx[crop]=1

    weed = (mask_rgb == [0,0,255]).all(axis=2)
    mask_idx[weed]=2

    return mask_idx


""" i = rgb_to_mask(cv2.imread("C:\\Users\\franc\\Desktop\\Francisco\\DTU\\Thesis\\data\\Tiles\\RedEdge\\000\\groundtruth\\000_frame0008_GroundTruth_color.png"))
print(i)
print(i.shape)
print(np.unique(i)) """





script_dir = Path(__file__).resolve().parent

project_root = script_dir.parent

data_dir = project_root / "data" / "Tiles" / "RedEdge" / "000"

gt_dir = data_dir / "groundtruth"



gt_files = list(gt_dir.glob("*_GroundTruth_color.png"))

for gt_path in gt_files:

    file_name = gt_path.name # from windowpath (...) to ()...
    parts = file_name.split("_")
    frame_id = parts[1]  # framexxxx
    #print(f"Original name file: {file_name} | ID: {frame_id}")
    spectral_name = frame_id + ".png"
    print(spectral_name)
    spectraldir = data_dir/ "tile" / "B" / spectral_name
    print(spectraldir)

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

            # Normalize pixel values to [0, 1] range
            image_np = image_np.astype(np.float32) / 255.0

            # Load and convert the ground truth mask to class indeces (0,1,2)
            gt_image_bgr = cv2.imread(str(gt_path))
            gt_image_rgb = cv2.cvtColor(gt_image_bgr, cv2.COLOR_BGR2RGB)
            mask_np = rgb_to_mask(gt_image_rgb)

            # Convert numpy arrays to torch tensors
            image_tensor = torch.from_numpy(image_np).float().permute(2, 0, 1) #(C, H, W) -> (C, H, W) 
            mask_tensor = torch.from_numpy(mask_np).long() # Convert to type long for loss functions like CrossEntropyLoss. Same as torch.int64

            return image_tensor, mask_tensor
            

        


# # Caminho para o teu ficheiro CIR
# path_cir = r"C:\Users\franc\Desktop\Francisco\DTU\Thesis\data\Tiles\RedEdge\000\tile\CIR\frame0008.png"
# path_ndvi = r"C:\Users\franc\Desktop\Francisco\DTU\Thesis\data\Tiles\RedEdge\000\tile\NDVI\frame0008.png"
# path_rgb = r"C:\Users\franc\Desktop\Francisco\DTU\Thesis\data\Tiles\RedEdge\000\tile\RGB\frame0008.png"
# path_re = r"C:\Users\franc\Desktop\Francisco\DTU\Thesis\data\Tiles\RedEdge\000\tile\RE\frame0008.png"
# path_G = r"C:\Users\franc\Desktop\Francisco\DTU\Thesis\data\Tiles\RedEdge\000\tile\G\frame0008.png"
# path_B = r"C:\Users\franc\Desktop\Francisco\DTU\Thesis\data\Tiles\RedEdge\000\tile\B\frame0008.png"
# path_R = r"C:\Users\franc\Desktop\Francisco\DTU\Thesis\data\Tiles\RedEdge\000\tile\R\frame0008.png"
# path_NIR = r"C:\Users\franc\Desktop\Francisco\DTU\Thesis\data\Tiles\RedEdge\000\tile\NIR\frame0008.png"
# # Ler a imagem com o OpenCV
# img = cv2.imread(path_cir)
# img_ndvi = cv2.imread(path_ndvi)
# img_rgb = cv2.imread(path_rgb)
# img_re = cv2.imread(path_re)
# img_G = cv2.imread(path_G)
# img_B = cv2.imread(path_B)
# img_R = cv2.imread(path_R)
# img_NIR = cv2.imread(path_NIR)

# Ver as dimensões (shape)
# print("Shape da imagem CIR:", img.shape)
# print("Shape da imagem NDVI:", img_ndvi.shape)
# print("Shape da imagem RGB:", img_rgb.shape)
# print("Shape da imagem RE:", img_re.shape)
# print("Shape da imagem G:", img_G.shape)
# print("Shape da imagem B:", img_B.shape)
# print("Shape da imagem R:", img_R.shape)
# print("Shape da imagem NIR:", img_NIR.shape)


# print pixel values central pixel
# print("Pixel value CIR:", img[img.shape[0]//2, img.shape[1]//2])
# print("Pixel value NDVI:", img_ndvi[img_ndvi.shape[0]// 2 + 1, img_ndvi.shape[1]//2])
# print("Pixel value RGB:", img_rgb[img_rgb.shape[0]//2, img_rgb.shape[1]//2])
# print("Pixel value RE:", img_re[img_re.shape[0] //2+1, img_re.shape[1]//2])
# print("Pixel value G:", img_G[img_G.shape[0]//2 +1, img_G.shape[1]//2])
# print("Pixel value B:", img_B[img_B.shape[0]//2 +1, img_B.shape[1]//2])
# print("Pixel value R:", img_R[img_R.shape[0]//2 +1, img_R.shape[1]//2])
# print("Pixel value NIR:", img_NIR[img_NIR.shape[0]//2 +2, img_NIR.shape[1]//2])    

# print("Max pixel value CIR:", img.max())
# print("Max pixel value NDVI:", img_ndvi.max())
# print("Max pixel value RGB:", img_rgb.max())
# print("Max pixel value RE:", img_re.max())
# print("Max pixel value G:", img_G.max())
# print("Max pixel value B:", img_B.max())
# print("Max pixel value R:", img_R.max())
# print("Max pixel value NIR:", img_NIR.max())


