"""
Bernoulli Model Example from Section 6.1 of the paper
"Ensemble Kalman filter based sequential Monte Carlo sampler for sequential Bayesian inference"

This implements the test case described in Section 6.1:
- Bernoulli equation: dv/dτ - v = -v³, v(0) = x
- Analytical solution: v(τ) = x(x² + (1-x²)e^(-2τ))^(-1/2)
- Sequential inference problem to estimate initial condition x
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import uniform, norm
from enkf_smcs import EnKF_SMCS

class BernoulliModel:
    """
    Bernoulli equation model for testing EnKF-SMCS
    """
    
    def __init__(self, delta_t=0.3, T=50, sigma=0.4, true_x=1e-4):
        self.delta_t = delta_t  # Time step Δt
        self.T = T              # Number of time steps
        self.sigma = sigma      # Observation noise standard deviation
        self.true_x = true_x    # True initial condition
        
        # Time points
        self.times = np.arange(1, T+1) * delta_t
        
    def analytical_solution(self, x, tau):
        """
        Analytical solution: v(τ) = x(x² + (1-x²)e^(-2τ))^(-1/2)
        Equation (6.1b) from the paper
        """
        if np.abs(x) < 1e-12:  # Handle x ≈ 0 case
            return 0.0
        
        exp_term = np.exp(-2 * tau)
        denominator = x**2 + (1 - x**2) * exp_term
        
        if denominator <= 0:
            return 0.0
            
        return x / np.sqrt(denominator)
    
    def forward_model(self, x):
        """
        Forward model G_t(x) - evaluates solution at current time
        """
        # For sequential inference, we need to specify which time step
        # This will be set externally during the algorithm
        if not hasattr(self, 'current_time'):
            self.current_time = self.delta_t
            
        return self.analytical_solution(x, self.current_time)
    
    def generate_data(self):
        """
        Generate synthetic observations from the true model with noise
        """
        observations = []
        true_states = []
        
        for t in self.times:
            # True state at time t
            true_state = self.analytical_solution(self.true_x, t)
            true_states.append(true_state)
            
            # Add Gaussian noise
            observation = true_state + np.random.normal(0, self.sigma)
            observations.append(observation)
        
        return observations, true_states
    
    def likelihood_pdf(self, y_obs, y_pred):
        """
        Gaussian likelihood: π(y_t | x) = N(G_t(x), σ²)
        """
        return norm.pdf(y_obs, loc=y_pred, scale=self.sigma)
    
    def prior_sampler(self):
        """
        Sample from uniform prior U[-1, 10]
        """
        return uniform.rvs(loc=-1, scale=11)  # U[-1, 10]
    
    def prior_pdf(self, x):
        """
        Uniform prior density
        """
        if -1 <= x <= 10:
            return 1.0 / 11.0  # 1/(b-a) for uniform distribution
        else:
            return 0.0

def run_bernoulli_experiment(M=200, sigma=0.4, n_runs=1, plot_results=True):
    """
    Run the Bernoulli model experiment
    
    Parameters:
    -----------
    M : int
        Number of particles
    sigma : float
        Observation noise standard deviation
    n_runs : int
        Number of independent runs for averaging
    plot_results : bool
        Whether to plot the results
    """
    
    print(f"Running Bernoulli experiment with M={M}, σ={sigma}")
    print(f"True initial condition: x = {1e-4}")
    
    # Initialize model
    model = BernoulliModel(sigma=sigma)
    
    # Storage for results
    all_estimates = []
    all_errors = []
    
    for run in range(n_runs):
        print(f"\nRun {run + 1}/{n_runs}")
        
        # Generate data
        observations, true_states = model.generate_data()
        
        # Initialize EnKF-SMCS
        enkf_smcs = EnKF_SMCS(M=M, delta=1e-4)
        enkf_smcs.initialize(model.prior_sampler, model.prior_pdf)
        
        # Run sequential inference
        estimates = []
        errors = []
        
        for t, y_t in enumerate(observations):
            # Set current time for forward model
            model.current_time = model.times[t]
            
            # Observation noise covariance (scalar case)
            R_t = np.array([[model.sigma**2]])
            
            # Perform one step
            enkf_smcs.step(np.array([y_t]), model.forward_model, R_t, 
                          model.likelihood_pdf, model.prior_pdf)
            
            # Get current estimate (weighted mean)
            mean, cov, particles, weights = enkf_smcs.get_posterior_stats()
            estimates.append(mean[0] if hasattr(mean, '__len__') else mean)
            
            # Compute error
            error = abs(estimates[-1] - model.true_x)
            errors.append(error)
            
            if (t + 1) % 10 == 0:
                print(f"  Step {t+1}: estimate = {estimates[-1]:.6f}, error = {error:.6f}")
        
        all_estimates.append(estimates)
        all_errors.append(errors)
    
    # Average results across runs
    avg_estimates = np.mean(all_estimates, axis=0)
    avg_errors = np.mean(all_errors, axis=0)
    
    print(f"\nFinal Results:")
    print(f"True value: {model.true_x:.6f}")
    print(f"Final estimate: {avg_estimates[-1]:.6f}")
    print(f"Final error: {avg_errors[-1]:.6f}")
    print(f"Resampling occurred at steps: {enkf_smcs.resampled_steps}")
    
    if plot_results:
        plot_bernoulli_results(model, observations, true_states, avg_estimates, 
                             avg_errors, enkf_smcs.ess_history)
    
    return avg_estimates, avg_errors, enkf_smcs

def plot_bernoulli_results(model, observations, true_states, estimates, errors, ess_history):
    """
    Plot results of the Bernoulli experiment
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: Observations vs True States
    axes[0, 0].plot(model.times, true_states, 'b-', label='True state', linewidth=2)
    axes[0, 0].scatter(model.times, observations, c='red', s=20, alpha=0.6, label='Observations')
    axes[0, 0].set_xlabel('Time τ')
    axes[0, 0].set_ylabel('v(τ)')
    axes[0, 0].set_title(f'Bernoulli Model Data (σ = {model.sigma})')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Parameter Estimates
    time_steps = np.arange(1, len(estimates) + 1)
    axes[0, 1].plot(time_steps, estimates, 'g-', linewidth=2, label='EnKF-SMCS estimate')
    axes[0, 1].axhline(y=model.true_x, color='blue', linestyle='--', linewidth=2, label='True value')
    axes[0, 1].set_xlabel('Time step t')
    axes[0, 1].set_ylabel('Estimated x')
    axes[0, 1].set_title('Parameter Estimation')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Estimation Error
    axes[1, 0].semilogy(time_steps, errors, 'r-', linewidth=2)
    axes[1, 0].set_xlabel('Time step t')
    axes[1, 0].set_ylabel('|estimate - truth|')
    axes[1, 0].set_title('Estimation Error (log scale)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Effective Sample Size
    axes[1, 1].plot(time_steps, ess_history, 'purple', linewidth=2)
    axes[1, 1].axhline(y=len(estimates)/2, color='red', linestyle='--', alpha=0.7, label='ESS threshold')
    axes[1, 1].set_xlabel('Time step t')
    axes[1, 1].set_ylabel('Effective Sample Size')
    axes[1, 1].set_title('ESS Evolution')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def compare_noise_levels():
    """
    Compare performance for different noise levels as in the paper
    """
    noise_levels = [0.4, 0.8]
    M = 200
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    for i, sigma in enumerate(noise_levels):
        print(f"\n=== Testing σ = {sigma} ===")
        estimates, errors, enkf_smcs = run_bernoulli_experiment(M=M, sigma=sigma, 
                                                               n_runs=1, plot_results=False)
        
        time_steps = np.arange(1, len(errors) + 1)
        axes[i].semilogy(time_steps, errors, 'b-', linewidth=2, label='EnKF-SMCS')
        axes[i].set_xlabel('Time step t')
        axes[i].set_ylabel('|estimate - truth|')
        axes[i].set_title(f'Estimation Error (σ = {sigma})')
        axes[i].grid(True, alpha=0.3)
        axes[i].legend()
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Run single experiment with visualization
    print("=== Single Bernoulli Experiment ===")
    estimates, errors, enkf_smcs = run_bernoulli_experiment(M=200, sigma=0.4, n_runs=1)
    
    # Compare different noise levels
    print("\n=== Comparing Different Noise Levels ===")
    compare_noise_levels()
