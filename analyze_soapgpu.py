#!/usr/bin/env python
"""
Script d'analyse pour les données SOAPGPU avec AESTRA
Exemple d'utilisation du modèle entraîné pour analyser les spectres
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from npz_data_loader import NPZDataLoader, update_synthetic_class_for_npz
from synthetic_data import Synthetic
from spender_model import SpectrumAutoencoder
import argparse


def load_trained_model(model_file, npz_file, n_latent=4):
    """
    Charge un modèle AESTRA entraîné

    Args:
        model_file (str): Chemin vers le fichier de modèle (.pt)
        npz_file (str): Fichier NPZ pour configurer les grilles de longueurs d'onde
        n_latent (int): Dimension de l'espace latent

    Returns:
        model: Modèle AESTRA chargé
        instrument: Instance Synthetic configurée
    """
    # Mettre à jour la classe Synthetic pour le dataset
    update_synthetic_class_for_npz(npz_file)

    # Créer l'instrument
    instrument = Synthetic()

    # Définir les paramètres du modèle (doivent correspondre à l'entraînement)
    wave_rest = Synthetic.wave_rest
    n_hidden = (64, 256, 1024)

    # Créer le modèle
    model = SpectrumAutoencoder(
        instrument,
        wave_rest,
        n_latent=n_latent,
        n_hidden=n_hidden,
        n_aux=0,
        normalize=False,
    )

    # Charger les poids
    checkpoint = torch.load(model_file, map_location="cpu")
    model.load_state_dict(checkpoint["model"][0], strict=False)
    model.eval()

    return model, instrument


def analyze_spectra(model, instrument, npz_file, n_samples=10):
    """
    Analyse quelques spectres avec le modèle entraîné

    Args:
        model: Modèle AESTRA
        instrument: Instance Synthetic
        npz_file (str): Fichier NPZ avec les données
        n_samples (int): Nombre de spectres à analyser
    """
    # Charger les données
    loader = NPZDataLoader(npz_file)

    # Obtenir un échantillon de données
    data_loader = loader.get_data_loader_direct(
        batch_size=n_samples, shuffle=True, which="test"
    )

    # Prendre le premier batch
    batch = next(iter(data_loader))
    spec, weights, acf, ids = batch

    # Obtenir le template
    template_data = loader.get_template_data()
    template = template_data[0]

    with torch.no_grad():
        # Encoder les spectres dans l'espace latent
        s = model.encode(spec - template)

        # Estimer les vitesses radiales
        rv = model.estimate_rv(spec - template)

        # Reconstruire les spectres
        spec_reconstructed = model.decode(s)

        # Calculer les résidus
        residuals = spec - spec_reconstructed

    print(f"Analyse de {n_samples} spectres:")
    print(f"  Dimension de l'espace latent: {s.shape[1]}")
    print(f"  Vitesses radiales estimées (m/s): {rv.numpy().flatten()}")
    print(f"  RMS des résidus: {torch.std(residuals, dim=1).numpy()}")

    return {
        "spectra": spec.numpy(),
        "reconstructed": spec_reconstructed.numpy(),
        "latent": s.numpy(),
        "rv": rv.numpy(),
        "residuals": residuals.numpy(),
        "wavelength": instrument.wave_obs.numpy(),
        "template": template.numpy(),
    }


def plot_analysis(results, save_plots=True, output_dir="plots"):
    """
    Crée des graphiques d'analyse des résultats

    Args:
        results (dict): Résultats de l'analyse
        save_plots (bool): Sauvegarder les graphiques
        output_dir (str): Répertoire de sortie
    """
    import os

    if save_plots:
        os.makedirs(output_dir, exist_ok=True)

    # Configuration des graphiques
    plt.style.use("default")

    # 1. Spectres originaux vs reconstruits
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Analyse AESTRA - Spectres SOAPGPU", fontsize=16)

    wavelength = results["wavelength"]
    n_plot = min(4, len(results["spectra"]))

    for i in range(n_plot):
        row = i // 2
        col = i % 2
        ax = axes[row, col]

        ax.plot(wavelength, results["spectra"][i], "b-", alpha=0.7, label="Original")
        ax.plot(
            wavelength,
            results["reconstructed"][i],
            "r--",
            alpha=0.8,
            label="Reconstruit",
        )
        ax.set_xlabel("Longueur d'onde (Å)")
        ax.set_ylabel("Flux")
        ax.set_title(f"Spectre {i + 1} (RV = {results['rv'][i, 0]:.1f} m/s)")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_plots:
        plt.savefig(
            f"{output_dir}/spectra_comparison.png", dpi=300, bbox_inches="tight"
        )
    plt.show()

    # 2. Résidus
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    for i in range(n_plot):
        ax.plot(
            wavelength, results["residuals"][i], alpha=0.7, label=f"Spectre {i + 1}"
        )

    ax.set_xlabel("Longueur d'onde (Å)")
    ax.set_ylabel("Résidus (Original - Reconstruit)")
    ax.set_title("Résidus de Reconstruction")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_plots:
        plt.savefig(f"{output_dir}/residuals.png", dpi=300, bbox_inches="tight")
    plt.show()

    # 3. Espace latent (si 2D ou plus)
    if results["latent"].shape[1] >= 2:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))

        scatter = ax.scatter(
            results["latent"][:, 0],
            results["latent"][:, 1],
            c=results["rv"].flatten(),
            cmap="viridis",
            alpha=0.7,
        )
        ax.set_xlabel("Dimension latente 1")
        ax.set_ylabel("Dimension latente 2")
        ax.set_title("Espace Latent (coloré par RV)")
        plt.colorbar(scatter, label="Vitesse radiale (m/s)")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        if save_plots:
            plt.savefig(f"{output_dir}/latent_space.png", dpi=300, bbox_inches="tight")
        plt.show()

    # 4. Distribution des vitesses radiales
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    ax.hist(results["rv"].flatten(), bins=20, alpha=0.7, edgecolor="black")
    ax.set_xlabel("Vitesse radiale estimée (m/s)")
    ax.set_ylabel("Nombre de spectres")
    ax.set_title("Distribution des Vitesses Radiales")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_plots:
        plt.savefig(f"{output_dir}/rv_distribution.png", dpi=300, bbox_inches="tight")
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Analyser les données SOAPGPU avec AESTRA"
    )
    parser.add_argument("model_file", help="Fichier de modèle AESTRA (.pt)")
    parser.add_argument("npz_file", help="Fichier de données NPZ")
    parser.add_argument(
        "-n", "--n_samples", type=int, default=10, help="Nombre de spectres à analyser"
    )
    parser.add_argument(
        "-l", "--latents", type=int, default=4, help="Dimension de l'espace latent"
    )
    parser.add_argument(
        "--no_plots", action="store_true", help="Ne pas afficher les graphiques"
    )
    parser.add_argument(
        "--output_dir", default="plots", help="Répertoire de sortie pour les graphiques"
    )

    args = parser.parse_args()

    print(f"Chargement du modèle: {args.model_file}")
    print(f"Dataset: {args.npz_file}")

    try:
        # Charger le modèle
        model, instrument = load_trained_model(
            args.model_file, args.npz_file, args.latents
        )
        print("✓ Modèle chargé avec succès")

        # Analyser les spectres
        results = analyze_spectra(model, instrument, args.npz_file, args.n_samples)
        print("✓ Analyse terminée")

        # Créer les graphiques
        if not args.no_plots:
            plot_analysis(results, save_plots=True, output_dir=args.output_dir)
            print(f"✓ Graphiques sauvegardés dans {args.output_dir}/")

    except Exception as e:
        print(f"❌ Erreur: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
