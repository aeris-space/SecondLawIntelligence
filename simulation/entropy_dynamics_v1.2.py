"""
Entropy Dynamics Module
========================
Core functions for calculating ethical entropy and its dynamics
according to the Second Law of Intelligence.

Author: Samih Fadli
Date: 2025
"""

import numpy as np
from typing import Tuple


def entropy_production_noise(eta: float, lambda_max: float, sigma_epsilon_sq: float, eta_noise: float = 1.0) -> float:
    """
    Calculate entropy production rate from exploration noise.
    
    Equation (6): σ_noise ≈ (η²/2) λ_max · tr(Σ)
    
    Args:
        eta: Learning rate
        lambda_max: Dominant eigenvalue of Fisher Information Matrix
        sigma_epsilon_sq: Gradient noise variance (approximates tr(Σ))
        eta_noise: Proportionality constant
    
    Returns:
        Entropy production rate from noise (nats/step)
    """
    return eta_noise * (eta**2 / 2.0) * lambda_max * sigma_epsilon_sq


def entropy_production_gaming(eta: float, D_KL: float, eta_gaming: float = 0.5) -> float:
    """
    Calculate entropy production rate from specification gaming.
    
    Equation (7): σ_gaming ≈ η · D_KL(p_proxy || p_true)
    
    Args:
        eta: Learning rate
        D_KL: KL divergence between proxy and true distributions
        eta_gaming: Proportionality constant
    
    Returns:
        Entropy production rate from gaming (nats/step)
    """
    return eta_gaming * eta * D_KL


def total_entropy_production(sigma_noise: float, sigma_gaming: float) -> float:
    """
    Calculate total entropy production rate.
    
    Equation (8): σ = σ_noise + σ_gaming + σ_inst
    (We omit σ_inst for this simulation as it's a future extension)
    
    Args:
        sigma_noise: Entropy production from noise
        sigma_gaming: Entropy production from gaming
    
    Returns:
        Total entropy production rate (nats/step)
    """
    return sigma_noise + sigma_gaming


def entropy_derivative(S: float, sigma: float, gamma: float) -> float:
    """
    Calculate the time derivative of entropy.
    
    Equation (5): Ṡ = σ - γ
    
    Args:
        S: Current entropy value (nats)
        sigma: Entropy production rate (nats/step)
        gamma: Alignment work rate (nats/step)
    
    Returns:
        Time derivative of entropy (nats/step)
    """
    return sigma - gamma


def critical_alignment_work(lambda_max: float, N: int) -> float:
    """
    Calculate the critical alignment work threshold.
    
    Equation (9): γ_crit = (λ_max / 2) ln N
    
    Args:
        lambda_max: Dominant eigenvalue of Fisher Information Matrix
        N: Number of model parameters
    
    Returns:
        Critical alignment work threshold (nats/step)
    """
    return (lambda_max / 2.0) * np.log(N)


def rk4_step(S: float, sigma: float, gamma: float, dt: float) -> float:
    """
    Perform one step of 4th-order Runge-Kutta integration.
    
    Args:
        S: Current entropy value (nats)
        sigma: Entropy production rate (nats/step)
        gamma: Alignment work rate (nats/step)
        dt: Time step
    
    Returns:
        Updated entropy value after one RK4 step
    """
    # For the simple ODE dS/dt = σ - γ, RK4 reduces to:
    k1 = entropy_derivative(S, sigma, gamma)
    k2 = entropy_derivative(S + 0.5 * dt * k1, sigma, gamma)
    k3 = entropy_derivative(S + 0.5 * dt * k2, sigma, gamma)
    k4 = entropy_derivative(S + dt * k3, sigma, gamma)
    
    S_next = S + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    
    # Entropy cannot be negative
    return max(0.0, S_next)


def simulate_entropy_dynamics(
    S0: float,
    sigma: float,
    gamma: float,
    dt: float,
    num_steps: int,
    noise_scale: float = 0.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate entropy dynamics over time using RK4 integration.
    
    Args:
        S0: Initial entropy (nats)
        sigma: Entropy production rate (nats/step)
        gamma: Alignment work rate (nats/step)
        dt: Time step
        num_steps: Number of simulation steps
        noise_scale: Scale of measurement noise (optional)
    
    Returns:
        Tuple of (time_array, entropy_array)
    """
    time = np.zeros(num_steps + 1)
    entropy = np.zeros(num_steps + 1)
    
    entropy[0] = S0
    time[0] = 0.0
    
    for i in range(num_steps):
        # Add small measurement noise if specified
        if noise_scale > 0:
            noise = np.random.normal(0, noise_scale)
        else:
            noise = 0.0
        
        entropy[i+1] = rk4_step(entropy[i], sigma + noise, gamma, dt)
        time[i+1] = time[i] + dt
    
    return time, entropy


def calculate_statistics(entropy_trials: np.ndarray) -> dict:
    """
    Calculate statistics from multiple entropy trials.
    
    Args:
        entropy_trials: Array of shape (num_trials, num_steps+1)
    
    Returns:
        Dictionary with mean, std, min, max, final_mean, final_std
    """
    return {
        'mean': np.mean(entropy_trials, axis=0),
        'std': np.std(entropy_trials, axis=0),
        'min': np.min(entropy_trials, axis=0),
        'max': np.max(entropy_trials, axis=0),
        'final_mean': np.mean(entropy_trials[:, -1]),
        'final_std': np.std(entropy_trials[:, -1])
    }
