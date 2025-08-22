#!/usr/bin/env python
"""
NPZ Data Loader for AESTRA
Loads spectral data from .npz files and converts to AESTRA format
"""

import numpy as np
import torch
import pickle
import os
from torch.utils.data import DataLoader, TensorDataset
from synthetic_data import Synthetic


class NPZDataLoader:
    """
    Data loader for .npz files containing spectral data
    """

    def __init__(self, npz_file_path):
        """
        Initialize the NPZ data loader

        Args:
            npz_file_path (str): Path to the .npz file
        """
        self.npz_file_path = npz_file_path
        self._load_data()

    def _load_data(self):
        """Load data from the .npz file"""
        print(f"Loading data from {self.npz_file_path}")
        self.data = np.load(self.npz_file_path, allow_pickle=True)

        # Extract the main arrays
        self.wavegrid = self.data["wavegrid"]  # (2000,)
        self.template = self.data["template"]  # (2000,)
        self.spectra = self.data["spectra"]  # (1000, 2000)
        self.v_true = self.data["v_true"]  # (1000,) - true radial velocities
        self.time_values = self.data["time_values"]  # (1000,)

        # Optional: activity data
        if "activity" in self.data:
            self.activity = self.data["activity"]  # (1000, 2000)
        if "spectra_no_activity" in self.data:
            self.spectra_no_activity = self.data["spectra_no_activity"]  # (1000, 2000)

        print(
            f"Loaded {self.spectra.shape[0]} spectra with {self.spectra.shape[1]} wavelength points"
        )
        print(
            f"Wavelength range: {self.wavegrid.min():.2f} - {self.wavegrid.max():.2f}"
        )

    def convert_to_aestra_format(self, use_template_as_weights=True, snr_level=100.0):
        """
        Convert the loaded data to AESTRA format

        Args:
            use_template_as_weights (bool): If True, use template spectrum to estimate weights
            snr_level (float): Signal-to-noise ratio level for weight calculation

        Returns:
            tuple: (spec, weights, acf, IDs) in AESTRA format
        """
        n_spectra, n_pixels = self.spectra.shape

        # Convert spectra to torch tensors
        spec = torch.tensor(self.spectra, dtype=torch.float32)

        # Create weights (inverse variance)
        # Option 1: Use template-based SNR estimation
        if use_template_as_weights:
            # Estimate noise level from template
            template_torch = torch.tensor(self.template, dtype=torch.float32)
            # Assume Poisson noise: variance = signal
            noise_level = template_torch / snr_level
            # Create weights matrix (same for all spectra, based on template)
            weights = torch.ones_like(spec) / (
                noise_level + 1e-10
            )  # Add small constant to avoid division by zero
        else:
            # Option 2: Uniform weights
            weights = torch.ones_like(spec) * snr_level**2

        # Create autocorrelation function placeholders (not used in this case)
        acf = torch.zeros(n_spectra, dtype=torch.float32)

        # Create spectrum IDs
        IDs = torch.arange(n_spectra, dtype=torch.long)

        return spec, weights, acf, IDs

    def get_template_data(self):
        """
        Get template data in AESTRA format

        Returns:
            list: Template data as expected by AESTRA
        """
        template_torch = torch.tensor(self.template, dtype=torch.float32)
        # Return as a list with a single template spectrum
        return [template_torch]

    def save_as_pickle_batches(
        self,
        output_dir,
        dataset_name="npz_data",
        train_split=0.8,
        valid_split=0.1,
        batch_size=50,
        snr_level=100.0,
    ):
        """
        Save the data as pickle batches compatible with AESTRA

        Args:
            output_dir (str): Output directory for pickle files
            dataset_name (str): Name prefix for the dataset files
            train_split (float): Fraction of data for training
            valid_split (float): Fraction of data for validation
            batch_size (int): Number of spectra per batch
            snr_level (float): Signal-to-noise ratio for weight calculation
        """
        os.makedirs(output_dir, exist_ok=True)

        # Convert to AESTRA format
        spec, weights, acf, IDs = self.convert_to_aestra_format(snr_level=snr_level)
        n_spectra = spec.shape[0]

        # Split data into train/valid/test
        n_train = int(train_split * n_spectra)
        n_valid = int(valid_split * n_spectra)

        train_indices = torch.arange(0, n_train)
        valid_indices = torch.arange(n_train, n_train + n_valid)
        test_indices = torch.arange(n_train + n_valid, n_spectra)

        # Function to save batches
        def save_split(indices, split_name):
            if len(indices) == 0:
                return

            # Extract data for this split
            split_spec = spec[indices]
            split_weights = weights[indices]
            split_acf = acf[indices]
            split_ids = IDs[indices]

            # Save in batches
            n_batches = (len(indices) + batch_size - 1) // batch_size

            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, len(indices))

                batch_spec = split_spec[start_idx:end_idx]
                batch_weights = split_weights[start_idx:end_idx]
                batch_acf = split_acf[start_idx:end_idx]
                batch_ids = split_ids[start_idx:end_idx]

                batch_data = (batch_spec, batch_weights, batch_acf, batch_ids)

                if split_name == "train":
                    filename = f"{dataset_name}.pkl"
                elif split_name == "valid":
                    filename = f"{dataset_name}_valid.pkl"
                else:
                    filename = f"{dataset_name}_test.pkl"

                # For multiple batches, add batch number
                if n_batches > 1:
                    filename = filename.replace(".pkl", f"_batch{i}.pkl")

                filepath = os.path.join(output_dir, filename)

                with open(filepath, "wb") as f:
                    pickle.dump(batch_data, f)

                print(
                    f"Saved {split_name} batch {i}: {filepath} ({len(batch_spec)} spectra)"
                )

        # Save all splits
        save_split(train_indices, "train")
        save_split(valid_indices, "valid")
        save_split(test_indices, "test")

        # Save template data
        template_data = self.get_template_data()
        template_file = os.path.join(output_dir, f"{dataset_name}-template.pkl")
        with open(template_file, "wb") as f:
            pickle.dump(template_data, f)
        print(f"Saved template data: {template_file}")

        print(f"\nDataset summary:")
        print(f"  Total spectra: {n_spectra}")
        print(f"  Training: {len(train_indices)} spectra")
        print(f"  Validation: {len(valid_indices)} spectra")
        print(f"  Test: {len(test_indices)} spectra")
        print(f"  Wavelength points: {spec.shape[1]}")

    def get_data_loader_direct(
        self,
        batch_size=64,
        shuffle=True,
        train_split=0.8,
        which="train",
        snr_level=100.0,
    ):
        """
        Get a PyTorch DataLoader directly from the NPZ data

        Args:
            batch_size (int): Batch size
            shuffle (bool): Whether to shuffle the data
            train_split (float): Fraction of data for training
            which (str): "train", "valid", or "test"
            snr_level (float): Signal-to-noise ratio for weight calculation

        Returns:
            DataLoader: PyTorch DataLoader
        """
        # Convert to AESTRA format
        spec, weights, acf, IDs = self.convert_to_aestra_format(snr_level=snr_level)
        n_spectra = spec.shape[0]

        # Split data
        n_train = int(train_split * n_spectra)
        n_valid = int(0.1 * n_spectra)  # 10% for validation

        if which == "train":
            indices = torch.arange(0, n_train)
        elif which == "valid":
            indices = torch.arange(n_train, n_train + n_valid)
        else:  # test
            indices = torch.arange(n_train + n_valid, n_spectra)

        # Extract subset
        subset_spec = spec[indices]
        subset_weights = weights[indices]
        subset_acf = acf[indices]
        subset_ids = IDs[indices]

        # Create dataset and dataloader
        dataset = TensorDataset(subset_spec, subset_weights, subset_acf, subset_ids)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

        print(f"Created {which} DataLoader with {len(subset_spec)} spectra")
        return dataloader


def update_synthetic_class_for_npz(npz_file_path):
    """
    Update the Synthetic class to work with NPZ data wavelength grid

    Args:
        npz_file_path (str): Path to NPZ file to extract wavelength grid
    """
    # Load wavelength grid from NPZ file
    data = np.load(npz_file_path, allow_pickle=True)
    wavegrid = data["wavegrid"]

    # Update Synthetic class wavelength grid
    Synthetic._wave_obs = torch.tensor(wavegrid, dtype=torch.double)

    # Update rest frame wavelength (slightly broader range)
    wave_min = wavegrid.min() - 1.0
    wave_max = wavegrid.max() + 1.0
    n_points = len(wavegrid) + 100  # Slightly more points for rest frame
    Synthetic.wave_rest = torch.linspace(
        wave_min, wave_max, n_points, dtype=torch.double
    )

    print(f"Updated Synthetic class wavelength grids:")
    print(
        f"  Observed: {Synthetic._wave_obs.min():.2f} - {Synthetic._wave_obs.max():.2f} ({len(Synthetic._wave_obs)} points)"
    )
    print(
        f"  Rest frame: {Synthetic.wave_rest.min():.2f} - {Synthetic.wave_rest.max():.2f} ({len(Synthetic.wave_rest)} points)"
    )


# Example usage
if __name__ == "__main__":
    # Example of how to use the NPZ data loader
    npz_file = "soapgpu_ns1000_5000-5050_p100_k0p3_phi0_cubic.npz"

    # Update Synthetic class for this wavelength grid
    update_synthetic_class_for_npz(npz_file)

    # Load the data
    loader = NPZDataLoader(npz_file)

    # Option 1: Save as pickle batches (compatible with existing AESTRA pipeline)
    loader.save_as_pickle_batches("./data", "soapgpu_data", snr_level=100.0)

    # Option 2: Get direct DataLoader
    train_loader = loader.get_data_loader_direct(batch_size=64, which="train")
    valid_loader = loader.get_data_loader_direct(batch_size=64, which="valid")
