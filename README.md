# Multi-Spectral Crop & Weed Semantic Segmentation

Semantic segmentation of aerial agricultural imagery into **Background**, **Crop**, and **Weed** using a custom **ResUNet-a** architecture on the **WeedMap** dataset. This repository compares multi-spectral **NIR_R_G** (Near-Infrared, Red, Green) against standard **R_G_B** inputs and includes an interactive **Streamlit** application for qualitative error inspection.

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


### Interactive Error Inspection (Streamlit)
Launch the interactive web interface to inspect predictions, ground truth masks, and segmentation errors across test tiles:

```bash
streamlit run src/app.py
│   ├── NIR_R_G/              # Training logs and loss plots for NIR_R_G
│   ├── R_G_B/                # Training logs and loss plots for R_G_B
│   └── experiments_summary.csv
├── requirements.txt          # Python dependencies
└── README.md
