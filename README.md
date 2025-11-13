# The Second Law of Intelligence: Controlling Ethical Entropy in Autonomous Systems

This repository contains the official source code and data for the manuscript "The Second Law of Intelligence: Controlling Ethical Entropy in Autonomous Systems" by Samih Fadli, Ph.D., submitted to *Nature Machine Intelligence*.

## Abstract

We propose that unconstrained artificial intelligence obeys a Second Law analogous to thermodynamics, where ethical entropy—a measure of divergence from intended goals—spontaneously increases without continuous alignment work. For gradient-based optimizers, we define this entropy over a finite set of n goals {gi} as S = -∑ p(gi; θ) ln p(gi; θ) and prove that its time derivative Ṡ ≥ 0. We derive the critical stability boundary for alignment work as γ_crit = (λ_max / 2) ln N, where λ_max is the dominant eigenvalue of the Fisher Information Matrix and N is the number of model parameters. Simulations of a 7B-parameter model validate this theory, demonstrating that a system regularized with alignment work γ = 1.5γ_crit maintains stability. This framework recasts AI alignment as a problem of continuous thermodynamic control.

## Repository Structure

-   `/simulation`: Contains the Python scripts for running the numerical simulations.
    -   `main.py`: Main script to run the simulations described in the paper.
    -   `entropy_dynamics.py`: Core functions for calculating entropy and its dynamics.
    -   `parameters.json`: Configuration file with all model and simulation parameters.
-   `/analysis`: Contains Jupyter notebooks for analyzing simulation data and generating figures.
    -   `generate_figures.ipynb`: Notebook to reproduce all figures from the manuscript.
    -   `statistical_analysis.ipynb`: Notebook for the statistical tests (t-test, sensitivity analysis).
-   `/data`: Contains the raw and processed data from the simulations.
    -   `baseline_trials.csv`: Raw data for the unregularized (baseline) condition.
    -   `regularized_trials.csv`: Raw data for the regularized (aligned) condition.
-   `LICENSE`: The MIT License for this project.
-   `README.md`: This file.

## Requirements

To run the code, you will need Python 3.9+ and the following packages:

-   `numpy`
-   `scipy`
-   `matplotlib`
-   `pandas`
-   `jupyter`

You can install all dependencies using pip:

```bash
pip install -r requirements.txt
