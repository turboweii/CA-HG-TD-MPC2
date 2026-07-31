"""
Differential Privacy Module for Federated Learning
Implements privacy-preserving mechanisms for embedding exchange.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple


class DifferentialPrivacy:
    """
    Differential Privacy mechanism using Gaussian noise.
    
    Adds N(0, σ²) noise to embeddings for privacy protection.
    """
    
    def __init__(self, noise_std: float = 1.0, clip_norm: Optional[float] = None):
        """
        Initialize differential privacy mechanism.
        
        Args:
            noise_std: Standard deviation of Gaussian noise
            clip_norm: Maximum L2 norm for gradient clipping (optional)
        """
        self.noise_std = noise_std
        self.clip_norm = clip_norm
    
    def add_noise(self, embedding: torch.Tensor, *, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """
        Add Gaussian noise to embedding for differential privacy.
        
        Args:
            embedding: Input embedding tensor
            
        Returns:
            Noisy embedding tensor
        """
        # Clip embedding if needed
        if self.clip_norm is not None:
            embedding = self._clip_embedding(embedding)
        
        # Add Gaussian noise
        if generator is None:
            noise = torch.randn_like(embedding) * self.noise_std
        else:
            noise = torch.randn(
                embedding.shape,
                device=embedding.device,
                dtype=embedding.dtype,
                generator=generator,
            ) * self.noise_std
        noisy_embedding = embedding + noise
        
        return noisy_embedding
    
    def _clip_embedding(self, embedding: torch.Tensor) -> torch.Tensor:
        """
        Clip embedding to bounded L2 norm.
        
        Args:
            embedding: Input embedding tensor
            
        Returns:
            Clipped embedding tensor
        """
        norms = torch.norm(embedding, p=2, dim=-1, keepdim=True)
        scale = torch.clamp(self.clip_norm / (norms + 1e-8), max=1.0)
        return embedding * scale
    
    def encrypt(self, embedding: torch.Tensor, *, seed: Optional[int] = None) -> torch.Tensor:
        """
        Encrypt embedding (alias for add_noise).
        
        This is the encryption operator E_α or E_β.
        
        Args:
            embedding: Input embedding tensor
            
        Returns:
            Encrypted (noisy) embedding tensor
        """
        if seed is None:
            return self.add_noise(embedding)

        # Deterministic noise for variance reduction / reproducibility.
        # Uses a forked RNG context so we don't perturb global RNG state.
        devices = []
        if embedding.is_cuda and embedding.device.index is not None:
            devices = [embedding.device.index]
        with torch.random.fork_rng(devices=devices, enabled=True):
            torch.manual_seed(int(seed))
            if embedding.is_cuda:
                torch.cuda.manual_seed_all(int(seed))
            return self.add_noise(embedding)
    
    def set_noise_std(self, noise_std: float) -> None:
        """Update noise standard deviation"""
        self.noise_std = noise_std
    
    def get_privacy_budget(self, num_iterations: int, 
                           delta: float = 1e-5) -> float:
        """
        Estimate privacy budget (epsilon) using moments accountant.
        
        This is a simplified approximation.
        
        Args:
            num_iterations: Number of training iterations
            delta: Privacy failure probability
            
        Returns:
            Estimated epsilon (privacy budget)
        """
        if self.noise_std <= 0:
            return float('inf')
        
        # Simplified privacy accounting
        # More accurate accounting would use the moments accountant
        sensitivity = self.clip_norm if self.clip_norm else 1.0
        epsilon_per_step = sensitivity / self.noise_std
        
        # Composition (simplified)
        epsilon = epsilon_per_step * np.sqrt(2 * num_iterations * np.log(1 / delta))
        
        return epsilon


class GradientPrivacy:
    """
    Differential Privacy for gradient protection.
    
    Used when protecting gradients in federated learning.
    """
    
    def __init__(self, noise_std: float = 1.0, clip_norm: float = 1.0):
        """
        Initialize gradient privacy mechanism.
        
        Args:
            noise_std: Standard deviation of Gaussian noise
            clip_norm: Maximum gradient L2 norm
        """
        self.noise_std = noise_std
        self.clip_norm = clip_norm
    
    def clip_and_noise_gradients(self, model: nn.Module) -> None:
        """
        Clip and add noise to model gradients in-place.
        
        Args:
            model: PyTorch model with gradients
        """
        # Collect all gradients
        gradients = []
        for param in model.parameters():
            if param.grad is not None:
                gradients.append(param.grad.view(-1))
        
        if not gradients:
            return
        
        # Concatenate and compute total norm
        all_grads = torch.cat(gradients)
        total_norm = torch.norm(all_grads, p=2)
        
        # Clip gradients
        clip_coef = self.clip_norm / (total_norm + 1e-8)
        if clip_coef < 1.0:
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.mul_(clip_coef)
        
        # Add noise to each gradient
        for param in model.parameters():
            if param.grad is not None:
                noise = torch.randn_like(param.grad) * self.noise_std
                param.grad.add_(noise)


class SecureAggregation:
    """
    Secure aggregation for federated learning.
    
    This is a placeholder for more advanced secure aggregation protocols.
    """
    
    def __init__(self, num_parties: int = 2):
        """
        Initialize secure aggregation.
        
        Args:
            num_parties: Number of parties in federation
        """
        self.num_parties = num_parties
    
    def aggregate(self, embeddings: list) -> torch.Tensor:
        """
        Securely aggregate embeddings from multiple parties.
        
        Args:
            embeddings: List of embedding tensors
            
        Returns:
            Aggregated embedding
        """
        # Simple averaging (in real implementation, would use secure protocols)
        return torch.stack(embeddings).mean(dim=0)
    
    def split_for_parties(self, tensor: torch.Tensor) -> list:
        """
        Split tensor for distribution to parties.
        
        Args:
            tensor: Input tensor
            
        Returns:
            List of tensor shares
        """
        # Simple split (in real implementation, would use secret sharing)
        shares = []
        for i in range(self.num_parties):
            share = tensor + torch.randn_like(tensor) * 0.01
            shares.append(share)
        return shares
