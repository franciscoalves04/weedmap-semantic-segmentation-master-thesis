# Multi-Spectral Crop & Weed Semantic Segmentation

Semantic segmentation of aerial agricultural imagery into **Background**, **Crop**, and **Weed** using a custom **ResUNet-a** architecture on the **WeedMap** dataset. This repository compares multi-spectral **NIR_R_G** (Near-Infrared, Red, Green) against standard **R_G_B** inputs and includes an interactive **Streamlit** application (`src/app.py`) for qualitative error inspection.

---

## Project Overview

- **Task:** Multi-class semantic segmentation (`Background`, `Crop`, `Weed`) on `512x512` image tiles.
- **Architecture:** Custom **ResUNet-a** featuring residual blocks, atrous (dilated) convolutions, Pyramid Scene Parsing (PSP) pooling, and multi-task/deep supervision components.
- **Band Comparison:**
  - `NIR_R_G`: Near-Infrared (`840 nm`), Red, and Green channels.
  - `R_G_B`: Standard Red, Green, and Blue channels.
- **Data Split (WeedMap):**
  - **Training:** Folds `000`, `001`, `002`
  - **Validation:** Fold `004`
  - **Testing:** Fold `003`
- **Loss & Evaluation:**
  - Multi-class **Dice Loss** across classes during training.
  - Evaluated per class using **F1-score** and **Average Precision (AP)**.

---

## Repository Structure

```text
├── src/
│   ├── dataset.py            # WeedMap dataset loader and multi-spectral band selection
│   ├── model.py              # Custom ResUNet-a architecture implementation
│   ├── train.py              # Training pipeline and validation loop
│   ├── test.py               # Model evaluation on the test fold (F1-score & Average Precision)
│   ├── plot_experiments.py   # Training/validation loss and metric plotting scripts
│   ├── app.py                # Interactive Streamlit prototype for visual error inspection
│   └── train_job.sh          # HPC / cluster batch training script
├── experiments/
│   ├── NIR_R_G/              # Training logs and loss plots for NIR_R_G
│   ├── R_G_B/                # Training logs and loss plots for R_G_B
│   └── experiments_summary.csv
├── requirements.txt          # Python dependencies
└── README.md
```

*(Note: Trained model checkpoints `.pth` are excluded from Git version control due to GitHub file size limits and are submitted separately alongside the report.)*

---

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/franciscoalves04/weedmap-semantic-segmentation-master-thesis.git](https://github.com/franciscoalves04/weedmap-semantic-segmentation-master-thesis.git)
   cd weedmap-semantic-segmentation-master-thesis
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # Linux / macOS:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Running the Interactive Streamlit App (`app.py`)

To launch the Streamlit web application for visual inspection of segmentation predictions, ground truth masks, and error overlays:

1. Make sure your virtual environment is activated (`venv`).
2. From the root directory of the repository, run:
   ```bash
   streamlit run src/app.py
   ```
   *(If you are already inside the `src/` folder, run `streamlit run app.py` instead.)*
3. Streamlit will start a local server and automatically open the app in your browser at `http://localhost:8501`.

---

## Training & Evaluation

### 1. Training
Run `src/train.py` (or submit `src/train_job.sh` on an HPC cluster) to train ResUNet-a on the desired spectral band configuration (`NIR_R_G` or `R_G_B`):
```bash
python src/train.py
```

### 2. Evaluation & Plots
Evaluate checkpoints on test fold `003` and generate training curves:
```bash
python src/test.py
python src/plot_experiments.py
```
