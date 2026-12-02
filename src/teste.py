from pathlib import Path
from dataset import WeedMapDataset
import torch
# Configura o caminho correto a partir da raiz do projeto
script_dir = Path.cwd()  # ou o diretório atual
project_root = script_dir.parent if script_dir.name == "src" else script_dir
data_dir = project_root / "data" / "Tiles" / "RedEdge" / "003"

print(f"A procurar dados em: {data_dir}")

# Inicializa o dataset
dataset = WeedMapDataset(data_dir=data_dir, bands=["R", "G", "B"])

print(f"Total de imagens no dataset: {len(dataset)}")

# Testa a primeira imagem e respetiva máscara
image, mask = dataset[19]

print("Dimensões do tensor da máscara:", mask.shape)
print("Valores únicos encontrados na máscara:", torch.unique(mask).tolist())

background_pixels = (mask == 0).sum().item()
crop_pixels = (mask == 1).sum().item()
weed_pixels = (mask == 2).sum().item()

print(f"Píxeis de Background (Preto): {background_pixels}")
print(f"Píxeis de Crop (Verde): {crop_pixels}")
print(f"Píxeis de Weed (Vermelho): {weed_pixels}")