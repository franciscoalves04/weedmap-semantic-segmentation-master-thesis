#!/bin/sh
#BSUB -J resunet_weed_training
#BSUB -q gpuv100
#BSUB -W 12:00

#BSUB -R "rusage[mem=16GB]"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -gpu "num=1:mode=exclusive_process"

#BSUB -e training_%J.err
#BSUB -o training_%J.out

# --- ENVIRONMENT SETUP ---
# Ativa o venv local criado na pasta thesis
source ~/thesis/venv/bin/activate

# --- EXECUTION ---
echo "Starting ResUNet-a training on DTU HPC GPU..."
python src/train.py
echo "Training finished successfully!"