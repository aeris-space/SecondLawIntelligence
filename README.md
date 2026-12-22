# The Second Law of Intelligence: Controlling Ethical Entropy in Autonomous Systems

![Author: Samih Fadli, Ph.D.](https://img.shields.io/badge/Author-Samih%20Fadli%2C%20Ph.D.-white?labelColor=red)
[![npj Artificial Intelligence](https://img.shields.io/badge/npj%20Artificial%20Intelligence-under%20review-blueviolet)](https://www.nature.com/npjai/)
[![arXiv](https://img.shields.io/badge/arXiv-2511.10704-b31b1b.svg)](https://arxiv.org/abs/2511.10704)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)

This repository contains the official source code and data for the manuscript "The Second Law of Intelligence: Controlling Ethical Entropy in Autonomous Systems" by Samih Fadli, Ph.D., submitted to npj Artificial Intelligence.

## Abstract

Unconstrained learning systems tend to drift away from their intended goals, yet we lack a simple law that predicts when this value drift will occur. Here we propose a Second Law of Intelligence that formalizes this phenomenon as the growth of an ethical entropy S(θ), a scalar that measures divergence between an AI system’s realized goals and its intended objective. Under standard stochastic gradient descent dynamics, we show that ethical entropy is driven upward by exploration noise and specification gaming unless continuous alignment work counteracts it. We derive a critical alignment-work threshold γ_crit = (λ_max / 2) ln N, where λ_max is the dominant eigenvalue of the Fisher information matrix and N is the number of model parameters, and show that it separates drifting from stable regimes. Simulations of a 7B-parameter language model confirm this prediction, revealing a clear transition between high- and low-entropy behavior. These results recast AI alignment as a thermodynamic control problem and provide quantitative stability margins for governing advanced autonomous systems..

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

## Citation

If you use this code or data, please cite:

```bibtex
@misc{fadli2025second,
  title={The Second Law of Intelligence: Controlling Ethical Entropy in Autonomous Systems},
  author={Fadli, Samih},
  year={2025},
  eprint={2511.10704},
  archivePrefix={arXiv},
  doi={10.48550/arXiv.2511.10704}
}
```
