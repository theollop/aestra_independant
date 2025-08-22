#!/bin/bash
# Script pour entraîner AESTRA avec votre dataset NPZ
# Usage: ./train_soapgpu.sh

set -e  # Arrêter le script en cas d'erreur

echo "=== Entraînement d'AESTRA avec le dataset SOAPGPU ==="
echo "Dataset: soapgpu_ns1000_5000-5050_p100_k0p3_phi0_cubic.npz"
echo "1000 spectres, 2000 points de longueur d'onde (5000-5050 Å)"

# Paramètres d'entraînement
NPZ_FILE="soapgpu_ns1000_5000-5050_p100_k0p3_phi0_cubic.npz"
OUTPUT_MODEL="aestra_soapgpu_model.pt"
LATENT_DIM=4
BATCH_SIZE=64
ITERATIONS=10000
LEARNING_RATE=1e-3
SNR=100.0

# Lancer l'entraînement
echo ""
echo "Paramètres d'entraînement:"
echo "  - Dimensions latentes: $LATENT_DIM"
echo "  - Taille de batch: $BATCH_SIZE"
echo "  - Itérations: $ITERATIONS"
echo "  - Taux d'apprentissage: $LEARNING_RATE"
echo "  - SNR: $SNR"
echo "  - Modèle de sortie: $OUTPUT_MODEL"
echo ""

/home/tliopis/Codes/aestra/.venv/bin/python train_aestra_npz.py \
    "$NPZ_FILE" \
    "$OUTPUT_MODEL" \
    --latents $LATENT_DIM \
    --batch_size $BATCH_SIZE \
    --iteration $ITERATIONS \
    --rate $LEARNING_RATE \
    --snr $SNR \
    --similarity \
    --consistency \
    --verbose

echo ""
echo "=== Entraînement terminé ! ==="
echo "Modèle sauvegardé: $OUTPUT_MODEL"
