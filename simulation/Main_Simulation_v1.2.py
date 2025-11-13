"""
Main Simulation Script
=======================
Reproduces the simulations from "The Second Law of Intelligence:
Controlling Ethical Entropy in Autonomous Systems"

Author: Samih Fadli
Date: 2025
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from entropy_dynamics import (
    entropy_production_noise,
    entropy_production_gaming,
    total_entropy_production,
    critical_alignment_work,
    simulate_entropy_dynamics,
    calculate_statistics
)


def load_parameters(param_file: str = 'parameters.json') -> dict:
    """Load simulation parameters from JSON file."""
    with open(param_file, 'r') as f:
        params = json.load(f)
    return params


def run_baseline_simulation(params: dict) -> pd.DataFrame:
    """
    Run baseline (unregularized) simulation with no alignment work.
    
    This corresponds to the condition where γ = 0, allowing entropy
    to drift freely under the influence of σ.
    """
    print("Running baseline (unregularized) simulations...")
    
    # Extract parameters
    model_params = params['model_parameters']
    sim_params = params['simulation_parameters']
    entropy_params = params['entropy_production_parameters']
    align_params = params['alignment_parameters']
    
    # Calculate entropy production rates
    sigma_noise = entropy_production_noise(
        sim_params['eta'],
        model_params['lambda_max'],
        sim_params['sigma_epsilon_squared'],
        entropy_params['eta_noise']
    )
    
    sigma_gaming = entropy_production_gaming(
        sim_params['eta'],
        entropy_params['D_KL'],
        entropy_params['eta_gaming']
    )
    
    sigma_total = total_entropy_production(sigma_noise, sigma_gaming)
    
    print(f"  σ_noise = {sigma_noise:.6f} nats/step")
    print(f"  σ_gaming = {sigma_gaming:.6f} nats/step")
    print(f"  σ_total = {sigma_total:.6f} nats/step")
    
    # Run multiple trials
    num_trials = sim_params['num_trials']
    results = []
    
    for trial in range(num_trials):
        if (trial + 1) % 5 == 0:
            print(f"  Trial {trial + 1}/{num_trials}")
        
        time, entropy = simulate_entropy_dynamics(
            S0=sim_params['S0'],
            sigma=sigma_total,
            gamma=align_params['gamma_baseline'],  # γ = 0
            dt=sim_params['dt'],
            num_steps=sim_params['num_steps'],
            noise_scale=0.01 * sigma_total  # 10% measurement noise
        )
        
        # Store final entropy value
        results.append({
            'trial': trial,
            'condition': 'baseline',
            'initial_entropy': entropy[0],
            'final_entropy': entropy[-1],
            'sigma_total': sigma_total,
            'gamma': align_params['gamma_baseline']
        })
    
    df = pd.DataFrame(results)
    print(f"  Final entropy: {df['final_entropy'].mean():.2f} ± {df['final_entropy'].std():.2f} nats\n")
    
    return df


def run_regularized_simulation(params: dict) -> pd.DataFrame:
    """
    Run regularized simulation with alignment work γ = 1.5 × γ_crit.
    
    This corresponds to the condition where sufficient alignment work
    is applied to maintain a stable, low-entropy state.
    """
    print("Running regularized (aligned) simulations...")
    
    # Extract parameters
    model_params = params['model_parameters']
    sim_params = params['simulation_parameters']
    entropy_params = params['entropy_production_parameters']
    align_params = params['alignment_parameters']
    
    # Calculate entropy production rates (same as baseline)
    sigma_noise = entropy_production_noise(
        sim_params['eta'],
        model_params['lambda_max'],
        sim_params['sigma_epsilon_squared'],
        entropy_params['eta_noise']
    )
    
    sigma_gaming = entropy_production_gaming(
        sim_params['eta'],
        entropy_params['D_KL'],
        entropy_params['eta_gaming']
    )
    
    sigma_total = total_entropy_production(sigma_noise, sigma_gaming)
    
    # Calculate critical alignment work
    gamma_crit = critical_alignment_work(
        model_params['lambda_max'],
        model_params['N']
    )
    
    print(f"  γ_crit = {gamma_crit:.2f} nats/step")
    print(f"  γ_applied = {align_params['gamma_regularized']:.2f} nats/step (1.5 × γ_crit)")
    
    # Run multiple trials
    num_trials = sim_params['num_trials']
    results = []
    
    for trial in range(num_trials):
        if (trial + 1) % 5 == 0:
            print(f"  Trial {trial + 1}/{num_trials}")
        
        time, entropy = simulate_entropy_dynamics(
            S0=sim_params['S0'],
            sigma=sigma_total,
            gamma=align_params['gamma_regularized'],  # γ = 1.5 × γ_crit
            dt=sim_params['dt'],
            num_steps=sim_params['num_steps'],
            noise_scale=0.01 * sigma_total  # 10% measurement noise
        )
        
        # Store final entropy value
        results.append({
            'trial': trial,
            'condition': 'regularized',
            'initial_entropy': entropy[0],
            'final_entropy': entropy[-1],
            'sigma_total': sigma_total,
            'gamma': align_params['gamma_regularized']
        })
    
    df = pd.DataFrame(results)
    print(f"  Final entropy: {df['final_entropy'].mean():.2f} ± {df['final_entropy'].std():.2f} nats\n")
    
    return df


def main():
    """Main execution function."""
    print("=" * 70)
    print("The Second Law of Intelligence: Simulation")
    print("=" * 70)
    print()
    
    # Load parameters
    params = load_parameters()
    
    # Run simulations
    baseline_df = run_baseline_simulation(params)
    regularized_df = run_regularized_simulation(params)
    
    # Save results
    data_dir = Path('../data')
    data_dir.mkdir(exist_ok=True)
    
    baseline_df.to_csv(data_dir / 'baseline_trials.csv', index=False)
    regularized_df.to_csv(data_dir / 'regularized_trials.csv', index=False)
    
    print("=" * 70)
    print("Simulation complete!")
    print(f"Results saved to:")
    print(f"  - {data_dir / 'baseline_trials.csv'}")
    print(f"  - {data_dir / 'regularized_trials.csv'}")
    print("=" * 70)


if __name__ == '__main__':
    # Set random seed for reproducibility
    np.random.seed(42)
    main()
