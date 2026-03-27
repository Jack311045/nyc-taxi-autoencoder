"""
Simple PyTorch Autoencoder for NYC Taxi Data.

This module implements a fully-connected autoencoder with a 2D bottleneck layer
for nonlinear dimensionality reduction of tabular taxi trip data.

Architecture:
  - Encoder: maps input features to 2D latent representation
  - Decoder: reconstructs original features from 2D latent representation
  - Loss: Mean Squared Error (MSE) for reconstruction
"""

import torch
import torch.nn as nn


class Autoencoder(nn.Module):
    """
    A simple fully-connected autoencoder with a 2D bottleneck.
    
    This network learns to compress high-dimensional tabular data (e.g., taxi trip features)
    into a 2D latent space for visualization, and can reconstruct the original features
    from that compressed representation.
    
    Architecture:
        Encoder: input_dim -> 128 -> 64 -> 16 -> 2
        Decoder: 2 -> 16 -> 64 -> 128 -> input_dim
    
    Parameters
    ----------
    input_dim : int
        Number of input features (determined by the preprocessed dataset).
    hidden_dims : list of int, optional
        Hidden layer dimensions for the encoder (before the bottleneck).
        Default: [128, 64, 16], resulting in encoder path: input -> 128 -> 64 -> 16 -> 2.
    bottleneck_dim : int, optional
        Dimension of the bottleneck (latent space). Default: 2 for 2D visualization.
    activation : torch.nn.Module, optional
        Activation function to use between hidden layers. Default: ReLU.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list = None,
        bottleneck_dim: int = 2,
        activation: nn.Module = None,
    ):
        super(Autoencoder, self).__init__()
        
        # Default configuration
        if hidden_dims is None:
            hidden_dims = [128, 64, 16]
        if activation is None:
            activation = nn.ReLU()
        
        self.input_dim = input_dim
        self.bottleneck_dim = bottleneck_dim
        
        # ============= ENCODER =============
        # Encoder maps from input_dim down to bottleneck_dim via hidden layers.
        # Example: 50 features -> 128 -> 64 -> 16 -> 2
        
        encoder_layers = []
        prev_dim = input_dim
        
        # Build encoder hidden layers
        for hidden_dim in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            encoder_layers.append(activation)  # ReLU or other nonlinearity
            prev_dim = hidden_dim
        
        # Final encoder layer: hidden -> bottleneck (linear, no activation)
        encoder_layers.append(nn.Linear(prev_dim, bottleneck_dim))
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # ============= DECODER =============
        # Decoder maps from bottleneck_dim back up to input_dim (symmetric path).
        # Example: 2 -> 16 -> 64 -> 128 -> 50 features
        
        decoder_layers = []
        
        # Reverse the hidden dimensions for decoder
        decoder_hidden_dims = list(reversed(hidden_dims))
        prev_dim = bottleneck_dim
        
        # Build decoder hidden layers
        for hidden_dim in decoder_hidden_dims:
            decoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            decoder_layers.append(activation)  # ReLU or other nonlinearity
            prev_dim = hidden_dim
        
        # Final decoder layer: hidden -> output (linear, no activation)
        # No activation on output because we want to reconstruct the original scale
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        
        self.decoder = nn.Sequential(*decoder_layers)
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode input data to the latent bottleneck representation.
        
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, input_dim).
        
        Returns
        -------
        torch.Tensor
            Latent representation of shape (batch_size, bottleneck_dim).
        """
        return self.encoder(x)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent representation back to original feature space.
        
        Parameters
        ----------
        z : torch.Tensor
            Latent tensor of shape (batch_size, bottleneck_dim).
        
        Returns
        -------
        torch.Tensor
            Reconstructed input of shape (batch_size, input_dim).
        """
        return self.decoder(z)
    
    def forward(self, x: torch.Tensor) -> tuple:
        """
        Forward pass: encode input to latent space, then decode back.
        
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, input_dim).
        
        Returns
        -------
        reconstruction : torch.Tensor
            Reconstructed output of shape (batch_size, input_dim).
        latent : torch.Tensor
            Latent representation of shape (batch_size, bottleneck_dim).
        """
        latent = self.encode(x)
        reconstruction = self.decode(latent)
        return reconstruction, latent


class AutoencoderTrainer:
    """
    Helper class to train an autoencoder model.
    
    This class handles the training and validation loop, losses, and checkpointing.
    """
    
    def __init__(
        self,
        model: Autoencoder,
        device: torch.device = None,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0,
    ):
        """
        Initialize the trainer.
        
        Parameters
        ----------
        model : Autoencoder
            The autoencoder model to train.
        device : torch.device, optional
            Device to train on (CPU or CUDA). Default: CPU.
        learning_rate : float, optional
            Learning rate for the optimizer. Default: 0.001.
        weight_decay : float, optional
            L2 regularization weight. Default: 0.0 (no regularization).
        """
        self.model = model
        self.device = device or torch.device("cpu")
        self.model.to(self.device)
        
        # Use MSE loss for reconstruction error
        self.criterion = nn.MSELoss()
        
        # Adam optimizer: adaptive learning rate optimizer that works well for autoencoders
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
    
    def train_epoch(self, train_loader):
        """
        Train for one epoch.
        
        Parameters
        ----------
        train_loader : torch.utils.data.DataLoader
            DataLoader with training batches.
        
        Returns
        -------
        float
            Average training loss for the epoch.
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch in train_loader:
            # Handle dictionaries, tuples (TensorDataset), and plain tensor batches
            if isinstance(batch, dict):
                x = batch.get("features", batch.get("x", batch.get("data")))
            elif isinstance(batch, (tuple, list)):
                x = batch[0]
            else:
                x = batch
            
            x = x.to(self.device)
            
            # Forward pass: get reconstruction
            reconstruction, _ = self.model(x)
            
            # Compute reconstruction loss
            loss = self.criterion(reconstruction, x)
            
            # Backward pass and optimize
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches if num_batches > 0 else 0.0
    
    def evaluate(self, val_loader):
        """
        Evaluate model on validation set (no gradients computed).
        
        Parameters
        ----------
        val_loader : torch.utils.data.DataLoader
            DataLoader with validation batches.
        
        Returns
        -------
        float
            Average validation loss.
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                # Handle dictionaries, tuples (TensorDataset), and plain tensor batches
                if isinstance(batch, dict):
                    x = batch.get("features", batch.get("x", batch.get("data")))
                elif isinstance(batch, (tuple, list)):
                    x = batch[0]
                else:
                    x = batch
                
                x = x.to(self.device)
                
                # Forward pass: get reconstruction
                reconstruction, _ = self.model(x)
                
                # Compute reconstruction loss
                loss = self.criterion(reconstruction, x)
                
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches if num_batches > 0 else 0.0
    
    def get_latent(self, data_loader):
        """
        Get latent representations for all data in the dataloader.
        
        Parameters
        ----------
        data_loader : torch.utils.data.DataLoader
            DataLoader with data batches.
        
        Returns
        -------
        torch.Tensor
            Concatenated latent representations of shape (total_samples, bottleneck_dim).
        """
        self.model.eval()
        latents = []
        
        with torch.no_grad():
            for batch in data_loader:
                # Handle dictionaries, tuples (TensorDataset), and plain tensor batches
                if isinstance(batch, dict):
                    x = batch.get("features", batch.get("x", batch.get("data")))
                elif isinstance(batch, (tuple, list)):
                    x = batch[0]
                else:
                    x = batch
                
                x = x.to(self.device)
                _, latent = self.model(x)
                latents.append(latent.cpu())
        
        return torch.cat(latents, dim=0)
