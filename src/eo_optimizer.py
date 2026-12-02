"""
eo_optimizer.py - Equilibrium Optimizer (EO) Algorithm for Hyperparameter Optimization.

Faramarzi et al. (2020) Equilibrium Optimizer:
Uses concentration vectors, an equilibrium pool of the 4 best candidates + 1 average candidate,
generation rate G, and exponential factor F.

CRITICAL RULE:
- EO evaluates candidate models strictly on Training and Validation data.
- NEVER touches the Test set.
- Once the best hyperparameters are found, they are LOCKED.
"""

import numpy as np


class EquilibriumOptimizer:
    """
    Equilibrium Optimizer (EO) for continuous and discrete hyperparameter tuning.
    """

    def __init__(
        self,
        eval_fn,
        param_bounds,
        param_types=None,
        pop_size=5,
        max_iter=3,
        seed=42,
        maximize=True,
    ):
        """
        Args:
            eval_fn: Callable taking a param dictionary and returning a scalar fitness score.
            param_bounds: Dict mapping param_name -> (min_val, max_val).
            param_types: Dict mapping param_name -> int, float, or 'log_float'.
            pop_size: Number of particles in the EO population (default: 5).
            max_iter: Number of EO iterations (default: 3).
            seed: Random seed for reproducibility.
            maximize: True if higher fitness is better (e.g., accuracy), False for loss.
        """
        self.eval_fn = eval_fn
        self.param_bounds = param_bounds
        self.param_names = list(param_bounds.keys())
        self.param_types = param_types or {}
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.seed = seed
        self.maximize = maximize
        self.rng = np.random.default_rng(seed)

        self.lower_bounds = np.array([param_bounds[k][0] for k in self.param_names], dtype=np.float64)
        self.upper_bounds = np.array([param_bounds[k][1] for k in self.param_names], dtype=np.float64)
        self.dim = len(self.param_names)

        self.history = []
        self.all_evaluations = []
        self.best_params = None
        self.best_fitness = -np.inf if maximize else np.inf

    def _decode_candidate(self, vector):
        params = {}
        for i, name in enumerate(self.param_names):
            val = vector[i]
            ptype = self.param_types.get(name, float)
            if ptype == int:
                params[name] = int(np.round(val))
            elif ptype == "log_float":
                params[name] = float(np.exp(val))
            else:
                params[name] = float(val)
        return params

    def _call_eval_fn(self, cand_params, seed):
        import inspect
        sig = inspect.signature(self.eval_fn)
        if "seed" in sig.parameters:
            return self.eval_fn(cand_params, seed=seed)
        return self.eval_fn(cand_params)

    def optimize(self, initial_candidate=None):
        """Run the Equilibrium Optimizer search."""
        print(f"\n[EO] Initializing Equilibrium Optimizer with population={self.pop_size}, iterations={self.max_iter}", flush=True)
        
        # 1. Initialize population uniformly within bounds
        population = self.rng.uniform(
            self.lower_bounds,
            self.upper_bounds,
            size=(self.pop_size, self.dim)
        )

        if initial_candidate is not None:
            init_vec = np.array([initial_candidate[k] for k in self.param_names], dtype=np.float64)
            population[0] = init_vec

        # 2. Evaluate initial population
        fitness = np.zeros(self.pop_size)
        for i in range(self.pop_size):
            cand_params = self._decode_candidate(population[i])
            cand_seed = int(self.seed + i + 1)
            print(f"  [EO] Evaluating initial candidate {i + 1}/{self.pop_size} (Seed: {cand_seed}): {cand_params}", flush=True)
            fit = self._call_eval_fn(cand_params, cand_seed)
            fitness[i] = fit
            self.all_evaluations.append({
                "iteration": 0,
                "candidate": i + 1,
                "seed": cand_seed,
                "params": cand_params,
                "fitness": float(fit),
                "preserved_elite": False
            })
            print(f"      -> Fitness (Validation Accuracy): {fit:.5f}", flush=True)

        # Best tracking
        sorted_idx = np.argsort(fitness)[::-1] if self.maximize else np.argsort(fitness)
        self.best_fitness = fitness[sorted_idx[0]]
        self.best_params = self._decode_candidate(population[sorted_idx[0]])
        self.history.append({"iteration": 0, "best_fitness": self.best_fitness, "best_params": self.best_params})

        # 3. Iteration loop
        for it in range(1, self.max_iter + 1):
            print(f"\n[EO] --- Iteration {it}/{self.max_iter} (Current Best Fitness: {self.best_fitness:.5f}) ---", flush=True)
            
            # Sort current population
            sorted_idx = np.argsort(fitness)[::-1] if self.maximize else np.argsort(fitness)
            sorted_pop = population[sorted_idx]
            sorted_fit = fitness[sorted_idx]

            # Construct Equilibrium Pool (Top 4 + Mean)
            n_pool = min(4, self.pop_size)
            eq_pool = sorted_pop[:n_pool].copy()
            eq_avg = np.mean(eq_pool, axis=0, keepdims=True)
            eq_pool = np.vstack([eq_pool, eq_avg])

            # Generation rate parameters
            a1 = 2.0
            a2 = 1.0
            GP = 0.5

            # Iteration time parameter
            t = (1.0 - (it - 1.0) / self.max_iter) ** (a2 * (it - 1.0) / self.max_iter)

            new_population = np.empty_like(population)

            for i in range(self.pop_size):
                # Randomly pick an equilibrium candidate
                eq_idx = self.rng.integers(0, len(eq_pool))
                C_eq = eq_pool[eq_idx]

                lambda_vec = self.rng.uniform(0.0, 1.0, size=self.dim)
                r = self.rng.uniform(0.0, 1.0, size=self.dim)

                # Exponential factor F
                F = a1 * np.sign(r - 0.5) * (np.exp(-lambda_vec * t) - 1.0)

                # Generation rate G
                r1 = self.rng.uniform(0.0, 1.0, size=self.dim)
                r2 = self.rng.uniform(0.0, 1.0, size=self.dim)
                GCP = np.where(r2 >= GP, 0.5 * r1, 0.0)
                G0 = GCP * (C_eq - lambda_vec * population[i])
                G = G0 * F

                # Update position
                updated_pos = C_eq + (population[i] - C_eq) * F + (G / (lambda_vec + 1e-10)) * (1.0 - F)

                # Preserve the overall best candidate (elitism)
                if i == 0:
                    updated_pos = sorted_pop[0].copy()

                # Boundary clipping
                new_population[i] = np.clip(updated_pos, self.lower_bounds, self.upper_bounds)

            # Evaluate new population
            for i in range(self.pop_size):
                cand_params = self._decode_candidate(new_population[i])
                if i == 0:
                    # Elitism: candidate 0 is the exact unchanged elite candidate from sorted_pop[0]
                    # Reuse its already-known fitness rather than stochastic retraining
                    fit = sorted_fit[0]
                    fitness[i] = fit
                    self.all_evaluations.append({
                        "iteration": it,
                        "candidate": 1,
                        "seed": None,
                        "params": cand_params,
                        "fitness": float(fit),
                        "preserved_elite": True
                    })
                    print(f"  [EO Iter {it}] Candidate 1/{self.pop_size} (Preserved Elite): {cand_params}", flush=True)
                    print(f"      -> Preserved Fitness (Validation Accuracy): {fit:.5f}", flush=True)
                else:
                    cand_seed = int(self.seed + 100 * it + i + 1)
                    print(f"  [EO Iter {it}] Candidate {i + 1}/{self.pop_size} (Seed: {cand_seed}): {cand_params}", flush=True)
                    fit = self._call_eval_fn(cand_params, cand_seed)
                    fitness[i] = fit
                    self.all_evaluations.append({
                        "iteration": it,
                        "candidate": i + 1,
                        "seed": cand_seed,
                        "params": cand_params,
                        "fitness": float(fit),
                        "preserved_elite": False
                    })
                    print(f"      -> Fitness (Validation Accuracy): {fit:.5f}", flush=True)

            population = new_population

            # Check new best
            best_idx = np.argmax(fitness) if self.maximize else np.argmin(fitness)
            current_iter_best_fit = fitness[best_idx]
            improved = (current_iter_best_fit > self.best_fitness) if self.maximize else (current_iter_best_fit < self.best_fitness)
            if improved:
                self.best_fitness = current_iter_best_fit
                self.best_params = self._decode_candidate(population[best_idx])
                print(f"  [EO] *** New Best Hyperparameters Found: {self.best_params} (Fitness: {self.best_fitness:.5f}) ***", flush=True)

            self.history.append({"iteration": it, "best_fitness": self.best_fitness, "best_params": self.best_params})

        print(f"\n[EO] Optimization Complete. Locked Best Hyperparameters: {self.best_params}", flush=True)
        return self.best_params, self.best_fitness, self.history
