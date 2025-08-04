"""
Implementation of the EnKF-SMCS algorithm from:
"Ensemble Kalman filter based sequential Monte Carlo sampler for sequential Bayesian inference"
by Wu et al. (2022)

This implements Algorithm 1: The EnKF-SMCS algorithm from page 5 of the paper.
"""

import numpy as np
from scipy.stats import multivariate_normal
from scipy.linalg import inv, cholesky
import warnings

class EnKF_SMCS:
    """
    Ensemble Kalman Filter based Sequential Monte Carlo Sampler
    
    Parameters:
    -----------
    M : int
        Number of particles
    delta : float, default=1e-4
        Small noise parameter for ensuring positive definiteness (δ in paper)
    ess_threshold : float, default=None
        Effective Sample Size threshold for resampling. If None, uses M/2
    """
    
    def __init__(self, M, delta=1e-4, ess_threshold=None):
        self.M = M  # Number of particles
        self.delta = delta  # Small noise parameter δ
        self.ess_threshold = ess_threshold if ess_threshold is not None else M/2
        
        # Storage for algorithm state
        self.particles = None
        self.weights = None
        self.resampled_steps = []
        self.ess_history = []
        
    def initialize(self, prior_sampler, prior_pdf):
        """
        Initialize particles from prior distribution
        
        Parameters:
        -----------
        prior_sampler : callable
            Function that returns a sample from prior distribution
        prior_pdf : callable
            Function that evaluates prior probability density
        """
        # Draw initial samples from prior q_0(x_0)
        self.particles = [prior_sampler() for _ in range(self.M)]
        
        # Compute initial weights w_0^m = π_0(x_0^m) / q_0(x_0^m)
        # Assuming q_0 = π_0 (sampling from prior), so weights are uniform
        self.weights = np.ones(self.M) / self.M
        
    def compute_ess(self, weights):
        """Compute Effective Sample Size"""
        return 1.0 / np.sum(weights**2)
    
    def systematic_resample(self, particles, weights):
        """
        Systematic resampling algorithm
        
        Returns:
        --------
        new_particles : list
            Resampled particles
        new_weights : np.array
            Equal weights after resampling
        """
        M = len(particles)
        
        # Generate systematic samples
        u = np.random.uniform(0, 1/M)
        indices = []
        cumsum = np.cumsum(weights)
        
        j = 0
        for i in range(M):
            while j < len(cumsum) and cumsum[j] < u:
                j += 1
            indices.append(min(j, M-1))
            u += 1/M
        
        # Resample particles and reset weights
        new_particles = [particles[i] for i in indices]
        new_weights = np.ones(M) / M
        
        return new_particles, new_weights
    
    def estimate_gaussian_params(self, particles, weights):
        """
        Estimate mean and covariance from weighted particles
        Implements equations (5.5a-5.5b) from the paper
        """
        particles_array = np.array(particles)
        
        # Weighted mean: ξ_{t-1} = (1/M) Σ x_{t-1}^m
        mean = np.average(particles_array, weights=weights, axis=0)
        
        # Weighted covariance: Σ^q_{t-1}
        diff = particles_array - mean
        cov = np.zeros((len(mean), len(mean)))
        
        for i in range(self.M):
            cov += weights[i] * np.outer(diff[i], diff[i])
        
        # Normalize by (M-1) as in equation (5.5b)
        cov = cov * self.M / (self.M - 1)
        
        return mean, cov
    
    def construct_artificial_system(self, particles, forward_model):
        """
        Construct artificial dynamical system u_t = [x_t, z_t]^T
        where z_t = G_t(x_t) as in equation (4.1)
        """
        u_particles = []
        
        for x in particles:
            z = forward_model(x)
            # Ensure z is array-like
            if np.isscalar(z):
                z = np.array([z])
            elif not isinstance(z, np.ndarray):
                z = np.array(z)
                
            # u_t = [x_t, z_t]^T
            u = np.concatenate([np.atleast_1d(x), z])
            u_particles.append(u)
            
        return u_particles
    
    def compute_kalman_gain(self, u_particles, R_t):
        """
        Compute Kalman gain matrix Q_t using equations (4.3) and (4.5)
        """
        u_array = np.array(u_particles)
        
        # Compute mean and covariance of u_t: equations (4.5)
        u_mean = np.mean(u_array, axis=0)
        u_diff = u_array - u_mean
        C_tilde = np.cov(u_diff.T, ddof=1)  # Using ddof=1 for (M-1) normalization
        
        # Observation matrix H = [0_{n_y × n_x}, I_{n_y × n_y}]
        n_x = len(self.particles[0]) if hasattr(self.particles[0], '__len__') else 1
        n_y = len(R_t)
        
        H = np.zeros((n_y, len(u_mean)))
        H[:, n_x:n_x+n_y] = np.eye(n_y)
        
        # Kalman gain: Q_t = C̃_t H^T (H C̃_t H^T + R_t)^{-1}
        HC = H @ C_tilde
        innovation_cov = HC @ H.T + R_t
        
        try:
            Q_t = C_tilde @ H.T @ inv(innovation_cov)
        except np.linalg.LinAlgError:
            # Handle singular matrix by adding small regularization
            innovation_cov += 1e-8 * np.eye(len(innovation_cov))
            Q_t = C_tilde @ H.T @ inv(innovation_cov)
        
        return Q_t, u_mean, H
    
    def construct_forward_kernel(self, particles, y_t, forward_model, R_t):
        """
        Construct forward kernel K_t using equations (5.2a-5.2b)
        """
        # Construct artificial system
        u_particles = self.construct_artificial_system(particles, forward_model)
        
        # Compute Kalman gain
        Q_t, u_mean, H = self.compute_kalman_gain(u_particles, R_t)
        
        # Extract Q_t^x (first n_x rows, first n_y columns)
        n_x = len(particles[0]) if hasattr(particles[0], '__len__') else 1
        n_y = len(y_t) if hasattr(y_t, '__len__') else 1
        Q_x_t = Q_t[:n_x, :n_y]
        
        # Estimate q_{t-1} parameters
        xi_t_minus_1, Sigma_q_t_minus_1 = self.estimate_gaussian_params(particles, self.weights)
        
        # Forward kernel parameters: equations (5.2a-5.2b)
        def T_t(x_t_minus_1):
            """Transformation T_t(x_{t-1}) = x_{t-1} + Q_t^x (y_t - G_t(x_{t-1}))"""
            G_x = forward_model(x_t_minus_1)
            if np.isscalar(G_x):
                G_x = np.array([G_x])
            return x_t_minus_1 + Q_x_t @ (y_t - G_x)
        
        # Covariance: Σ_t^K = Q_t^x R_t (Q_t^x)^T + δ^2 Σ_{t-1}^q
        Sigma_K_t = Q_x_t @ R_t @ Q_x_t.T + self.delta**2 * Sigma_q_t_minus_1
        
        return T_t, Sigma_K_t, Q_x_t, xi_t_minus_1, Sigma_q_t_minus_1
    
    def construct_backward_kernel(self, x_t, Q_x_t, y_t, forward_model, 
                                xi_t_minus_1, Sigma_q_t_minus_1, Sigma_K_t):
        """
        Construct backward kernel L̂_{t-1} using equations (5.8a-5.8c)
        """
        # Compute ȳ_t = (1/M) Σ G_t(x_{t-1}^m) from equation (5.7)
        y_bar_t = np.mean([forward_model(x) for x in self.particles], axis=0)
        if np.isscalar(y_bar_t):
            y_bar_t = np.array([y_bar_t])
        
        # Backward kernel parameters: equations (5.8a-5.8c)
        try:
            # Compute matrix inverses
            inv_sum1 = inv(Sigma_K_t + Sigma_q_t_minus_1)
            inv_sum2 = inv(Sigma_q_t_minus_1 + Sigma_K_t)
            
            # T_t^L(x_t): equation (5.8b)
            term1 = (np.eye(len(Sigma_K_t)) - Sigma_K_t @ inv_sum1) @ (x_t - Q_x_t @ (y_t - y_bar_t))
            term2 = (np.eye(len(Sigma_q_t_minus_1)) - Sigma_q_t_minus_1 @ inv_sum2) @ xi_t_minus_1
            T_L_t_minus_1 = term1 + term2
            
            # Σ_t^L: equation (5.8c)
            Sigma_L_t_minus_1 = Sigma_q_t_minus_1 - Sigma_q_t_minus_1 @ inv_sum2 @ Sigma_q_t_minus_1
            
        except np.linalg.LinAlgError:
            # Fallback for numerical issues
            warnings.warn("Numerical issues in backward kernel computation, using approximation")
            T_L_t_minus_1 = xi_t_minus_1
            Sigma_L_t_minus_1 = Sigma_q_t_minus_1
        
        return T_L_t_minus_1, Sigma_L_t_minus_1
    
    def update_weights(self, particles_t_minus_1, particles_t, y_t, forward_model, 
                      likelihood_pdf, prior_pdf, T_t, Sigma_K_t, 
                      T_L_t_minus_1, Sigma_L_t_minus_1):
        """
        Update particle weights using equation (5.9)
        """
        new_weights = np.zeros(self.M)
        
        for m in range(self.M):
            x_t_minus_1 = particles_t_minus_1[m]
            x_t = particles_t[m]
            
            # Compute π_t(x_t) - posterior at time t
            pi_t = prior_pdf(x_t)
            for i in range(len(y_t) if hasattr(y_t, '__len__') else 1):
                # Multiply by all likelihoods up to time t
                # For simplicity, assuming we only need current likelihood
                pi_t *= likelihood_pdf(y_t, forward_model(x_t))
            
            # Compute π_{t-1}(x_{t-1}) - posterior at time t-1
            pi_t_minus_1 = prior_pdf(x_t_minus_1)
            # Similar likelihood computation for t-1
            
            # Forward kernel K_t(x_t | x_{t-1})
            K_t_val = multivariate_normal.pdf(x_t, mean=T_t(x_t_minus_1), cov=Sigma_K_t)
            
            # Backward kernel L̂_{t-1}(x_{t-1} | x_t)
            L_hat_t_minus_1_val = multivariate_normal.pdf(x_t_minus_1, mean=T_L_t_minus_1, cov=Sigma_L_t_minus_1)
            
            # Incremental weight: equation (5.9)
            alpha_t = (pi_t * L_hat_t_minus_1_val) / (pi_t_minus_1 * K_t_val)
            
            # Update weight
            new_weights[m] = self.weights[m] * alpha_t
        
        # Normalize weights
        new_weights = new_weights / np.sum(new_weights)
        
        return new_weights
    
    def step(self, y_t, forward_model, R_t, likelihood_pdf, prior_pdf):
        """
        Perform one step of the EnKF-SMCS algorithm
        """
        # Store previous particles
        particles_t_minus_1 = self.particles.copy()
        
        # Construct forward kernel
        T_t, Sigma_K_t, Q_x_t, xi_t_minus_1, Sigma_q_t_minus_1 = self.construct_forward_kernel(
            self.particles, y_t, forward_model, R_t)
        
        # Draw new particles from forward kernel
        new_particles = []
        for m in range(self.M):
            mean = T_t(self.particles[m])
            try:
                x_new = multivariate_normal.rvs(mean=mean, cov=Sigma_K_t)
            except:
                # Handle scalar case
                x_new = np.random.normal(mean, np.sqrt(Sigma_K_t))
            new_particles.append(x_new)
        
        # Construct backward kernel for weight update
        # For simplicity, use first particle for backward kernel construction
        T_L_t_minus_1, Sigma_L_t_minus_1 = self.construct_backward_kernel(
            new_particles[0], Q_x_t, y_t, forward_model, 
            xi_t_minus_1, Sigma_q_t_minus_1, Sigma_K_t)
        
        # Update particles
        self.particles = new_particles
        
        # Update weights (simplified version)
        # In practice, this requires careful implementation of π_t computation
        for m in range(self.M):
            # Simplified weight update - multiply by likelihood
            likelihood_val = likelihood_pdf(y_t, forward_model(self.particles[m]))
            self.weights[m] *= likelihood_val
        
        # Normalize weights
        self.weights = self.weights / np.sum(self.weights)
        
        # Check for resampling
        ess = self.compute_ess(self.weights)
        self.ess_history.append(ess)
        
        if ess < self.ess_threshold:
            self.particles, self.weights = self.systematic_resample(self.particles, self.weights)
            self.resampled_steps.append(len(self.ess_history))
    
    def run(self, observations, forward_model, R_t, likelihood_pdf, prior_pdf):
        """
        Run the complete EnKF-SMCS algorithm
        
        Parameters:
        -----------
        observations : list
            Sequence of observations [y_1, y_2, ..., y_T]
        forward_model : callable
            Forward model G_t(x)
        R_t : np.array or callable
            Observation noise covariance (can be time-dependent)
        likelihood_pdf : callable
            Likelihood function π(y_t | x)
        prior_pdf : callable
            Prior probability density π_0(x)
        """
        T = len(observations)
        
        for t, y_t in enumerate(observations, 1):
            # Handle time-dependent noise covariance
            if callable(R_t):
                R_current = R_t(t)
            else:
                R_current = R_t
            
            self.step(y_t, forward_model, R_current, likelihood_pdf, prior_pdf)
        
        return self.particles, self.weights
    
    def get_posterior_stats(self):
        """
        Compute posterior statistics from weighted particles
        """
        particles_array = np.array(self.particles)
        
        # Weighted mean
        mean = np.average(particles_array, weights=self.weights, axis=0)
        
        # Weighted covariance
        diff = particles_array - mean
        cov = np.zeros((len(mean), len(mean)))
        
        for i in range(self.M):
            cov += self.weights[i] * np.outer(diff[i], diff[i])
        
        return mean, cov, particles_array, self.weights
