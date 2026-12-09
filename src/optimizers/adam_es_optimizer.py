import torch
import torch.optim as optim
import numpy as np
import scipy.stats
import os
from typing import Any, Dict, List, Tuple
from datetime import datetime
from ..agents.es_agent import ESAgent

def compute_centered_ranks(x: np.ndarray) -> np.ndarray:

    ranks = scipy.stats.rankdata(x)
    y = ranks.reshape(x.shape).astype(np.float32)
    y /= (x.size - 1)
    y -= 0.5
    return y

def extract_rewards_from_population(population: List[ESAgent]) -> np.ndarray:

    return np.array([agent.fitness for agent in population[1:]], dtype=np.float32)

def apply_reward_preprocessing(rewards: np.ndarray,
                               shaping: bool,
                               normalization: bool) -> np.ndarray:

    result = rewards.copy()

    if shaping:
        result = compute_centered_ranks(result)

    if normalization:
        r_std = result.std()
        if r_std > 1e-8:
            result = (result - result.mean()) / r_std

    return result

def create_perturbed_agent(
    base_agent: ESAgent,
    flatten_params: torch.Tensor,
    epsilon: np.ndarray,
    sigma: float,
    agent_id: str,
    param_lengths: List[int]
) -> Tuple[ESAgent, torch.Tensor]:

    device = flatten_params.device
    epsilon_tensor = torch.tensor(epsilon, dtype=torch.float32, device=device)
    perturbed_params = flatten_params.detach() + epsilon_tensor * sigma

    agent = base_agent.clone()
    agent.agent_id = agent_id

    param_list = []
    start = 0
    for length in param_lengths:
        end = start + length
        param_list.append(perturbed_params[start:end])
        start = end

    idx = 0
    for name, param in agent.policy.named_parameters():
        if param.requires_grad:
            param.data.copy_(param_list[idx].view(param.shape))
            idx += 1

    return agent, perturbed_params

class VanillaSampler:

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.current_D = None

    def sample(self, theta: np.ndarray, state: Dict[str, Any]) -> Tuple[np.ndarray, Dict]:

        N = state['population_size']
        D = len(theta)
        self.current_D = D

        eps = self.rng.normal(0, 1, (N, D))

        meta = {
            'tags': ['vanilla'] * N,
            'D': D,
            'gradient_mode': 'one_sided',
            'format': 'perturbations',
            'stats': {
                'vanilla_count': N,
            }
        }

        return eps, meta

    def update(self, delta_theta: np.ndarray, g: np.ndarray, meta: Dict):

        pass

    def get_info(self) -> Dict[str, Any]:

        return {'D': self.current_D}

class OneSidedEstimator:

    def __init__(self, config: Dict[str, Any]):
        self.reward_shaping = config.get('reward_shaping', True)
        self.reward_norm = config.get('reward_norm', True)
        self.minimization = config.get('minimization', True)

    def compute_gradient(self, population: List[ESAgent],
                        epsilons: List[np.ndarray],
                        sigma: float,
                        meta: Dict[str, Any]) -> Tuple[np.ndarray, Dict]:

        rewards_raw = extract_rewards_from_population(population)
        rewards_processed = apply_reward_preprocessing(
            rewards_raw.copy(), self.reward_shaping, self.reward_norm
        )

        stats = {
            'rewards_raw_mean': float(np.mean(rewards_raw)),
            'rewards_raw_std': float(np.std(rewards_raw)),
            'rewards_processed_mean': float(np.mean(rewards_processed)),
            'rewards_processed_std': float(np.std(rewards_processed))
        }

        rewards = rewards_processed
        current_epsilons = np.array(epsilons[1:])

        eps_norms = np.linalg.norm(current_epsilons, axis=1)
        stats.update({
            'eps_norm_mean': float(np.mean(eps_norms)),
            'eps_norm_std': float(np.std(eps_norms))
        })

        N = len(current_epsilons)
        grad = np.sum(current_epsilons * rewards.reshape(rewards.shape[0], 1), axis=0)
        grad /= max(N * sigma, 1e-12)

        if self.minimization:
            grad = -grad

        return grad, stats

class StatisticsCollector:

    _CSV_FIELDS = [
        ("gen", "d", 0, 'prod'),
        ("sigma", ".4f", 0, 'prod'),
        ("mode", "", "", 'prod'),

        ("rewards_raw_mean", ".4f", 0, 'prod'),
        ("rewards_raw_std", ".4f", 0, 'prod'),
        ("grad_norm", ".2e", 0, 'prod'),
        ("step_norm", ".2e", 0, 'prod'),

        ("nan_flag", "", False, 'always'),
        ("inf_flag", "", False, 'always'),
        ("sigma_match", "", True, 'always'),
    ]

    def __init__(self, config: Dict[str, Any]):
        self.log_file = None
        self.log_headers = None
        self.generation = 0

        es_config = config.get('es', {})
        sampling_config = es_config.get('sampling', {})
        self.sampling_mode = sampling_config.get('mode', 'vanilla')
        self.gradient_mode = 'one_sided'
        self.log_profile = es_config.get('log_profile', 'prod')

        self.thresholds = {
            'grad_jump': 10.0,
        }

    def init_log_file(self, log_dir: str = "results/logs", mode_name: str = "es"):

        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = f"{log_dir}/es_v2_stats_{mode_name}_{timestamp}.csv"

        self.log_headers = [key for key, _, _, _ in self._CSV_FIELDS]

        with open(self.log_file, 'w') as f:
            f.write(",".join(self.log_headers) + "\n")

        print(f"✅ v2统计日志将保存到: {self.log_file}")
        return self.log_file

    def collect(self, generation: int, optimizer_state: Dict[str, Any],
                sampler_stats: Dict[str, Any] = None,
                gradient_stats: Dict[str, Any] = None) -> Dict[str, Any]:

        self.generation = generation
        all_stats = {
            'gen': generation,
            **optimizer_state,
            **(sampler_stats or {}),
            **(gradient_stats or {})
        }
        return all_stats

    def log(self, all_stats: Dict[str, Any], should_log: bool = True):

        if not should_log:
            return

        self._write_csv(all_stats)
        self._print_console(all_stats)
        self._print_warnings(all_stats)

    def _write_csv(self, stats: Dict[str, Any]):

        if self.log_file is None:
            return

        csv_values = []
        for key in self.log_headers:
            value = stats.get(key, 0)
            fmt = next((f for k, f, _, _ in self._CSV_FIELDS if k == key), None)
            if fmt:
                csv_values.append(f"{value:{fmt}}")
            else:
                csv_values.append(str(value))

        try:
            with open(self.log_file, 'a') as f:
                f.write(",".join(csv_values) + "\n")
        except Exception as e:
            print(f"  ⚠️  Failed to write CSV log: {e}")

    def _print_console(self, stats: Dict[str, Any]):

        fields = []
        for key, fmt, _, _ in self._CSV_FIELDS:
            value = stats.get(key, 0)
            if fmt:
                fields.append(f"{key}={value:{fmt}}")
            else:
                fields.append(f"{key}={value}")

        mode_name = stats.get('mode', 'ES').upper()
        print(f"[{mode_name}] " + ", ".join(fields))

    def _print_warnings(self, stats: Dict[str, Any]):

        if stats.get('nan_flag', False) or stats.get('inf_flag', False):
            print(f"  🔴 CRITICAL: nan_flag={stats.get('nan_flag', False)}, "
                  f"inf_flag={stats.get('inf_flag', False)} (numerical explosion!)")

class AdamESOptimizer:

    def __init__(self, config: Dict[str, Any]):

        self.config = config
        self.name = config.get('name', 'adam_es_optimizer')
        self.generation = 0
        self.best_fitness = float('-inf') if config.get('maximization', True) else float('inf')
        self.best_individual = None

        self.population_size = config.get('population_size', 40)
        self.sigma_init = config.get('sigma_init', 0.025)
        self.sigma_curr = self.sigma_init
        self.sigma_decay = config.get('sigma_decay', 0.999)
        self.sigma_min = config.get('sigma_min', 0.01)
        self.learning_rate = config.get('learning_rate', 0.01)
        self.reward_shaping = config.get('reward_shaping', True)
        self.reward_norm = config.get('reward_norm', True)
        self.minimization = config.get('minimization', True)

        self.mu_model = None
        self.mu_model_flatten_params = None
        self.optimizer = None
        self.epsilons = []
        self.param_lengths = None

        self.fitness_history = []
        self.sigma_history = []

        sampling_config = config.get('sampling', {})
        mode = sampling_config.get('mode', 'vanilla')
        if mode != 'vanilla':
            print(f"⚠️  Warning: sampling mode '{mode}' is not supported in this version. "
                  f"Falling back to 'vanilla'. ")

        gradient_config = config.get('gradient', {})
        grad_mode = gradient_config.get('mode', 'one_sided')
        if grad_mode != 'one_sided':
            print(f"⚠️  Warning: gradient mode '{grad_mode}' is not supported in this version. "
                  f"Falling back to 'one_sided'. ")

        seed = config.get('seed', None)
        # for seed in (69283, 69922, 92648, 67083, 94126, 8575, 27740, 42694, 99050, 38279):
        #     config['seed'] = seed
        self.rng = np.random.default_rng(seed)

        self.noise_sampler = VanillaSampler(self.rng)
        self.gradient_estimator = OneSidedEstimator({
            'reward_shaping': self.reward_shaping,
            'reward_norm': self.reward_norm,
            'minimization': self.minimization
        })

        self.prev_theta = None
        self.current_meta = {}

        self.stats_collector = StatisticsCollector(config)

        shaping_str = "ON" if self.reward_shaping else "OFF"
        norm_str = "ON" if self.reward_norm else "OFF"

        print("=" * 80)
        print(f"AdamESOptimizer Configuration (Generation 0)")
        print("=" * 80)
        print(f"  Sampling Mode:     VANILLA")
        print(f"  Gradient Mode:     ONE_SIDED")
        print(f"  Reward Shaping:    {shaping_str}")
        print(f"  Reward Normalization: {norm_str}")
        print(f"  Population Size:   {self.population_size}")
        print(f"  Sigma Init:        {self.sigma_init}")
        print(f"  Sigma Decay:       {self.sigma_decay}")
        print(f"  Learning Rate:     {self.learning_rate}")
        print(f"  Minimization:      {self.minimization}")
        print("=" * 80)

    def init_population(self, init_agent: ESAgent, env: Any = None) -> List[ESAgent]:

        if self.population_size < 2:
            raise ValueError(
                f"population_size必须至少为2，当前为{self.population_size}。"
                f"ES需要多个样本来估计梯度方向。"
            )

        if self.mu_model is None:
            self.mu_model = init_agent
            self.mu_model_flatten_params, self.param_lengths = self._flatten_params(self.mu_model)
            self.mu_model_flatten_params.requires_grad = True

            self.optimizer = optim.Adam([self.mu_model_flatten_params], lr=self.learning_rate)

            mode_name = f"{self.noise_sampler.__class__.__name__}_one_sided"
            self.stats_collector.init_log_file(mode_name=mode_name)

        self.epsilons = []
        population = self._create_perturbations()
        return population

    def reset_center(self, init_agent: ESAgent):

        self.mu_model = init_agent
        self.mu_model_flatten_params, self.param_lengths = self._flatten_params(self.mu_model)
        self.mu_model_flatten_params.requires_grad = True
        self.optimizer = optim.Adam([self.mu_model_flatten_params], lr=self.learning_rate)
        self.prev_theta = None
        self.current_meta = {}
        self.epsilons = []

    def _flatten_params(self, agent: ESAgent) -> Tuple[torch.Tensor, List[int]]:

        params = []
        lengths = []
        device = next(agent.policy.parameters()).device

        for name, param in agent.policy.named_parameters():
            if param.requires_grad:
                param_data = param.data.to(device)
                params.append(param_data.flatten())
                lengths.append(param_data.numel())

        flatten_params = torch.cat(params).to(device)
        return flatten_params, lengths

    def _unflatten_params(self, flatten_params: torch.Tensor, lengths: List[int]) -> List[torch.Tensor]:

        params = []
        start = 0
        for length in lengths:
            end = start + length
            params.append(flatten_params[start:end])
            start = end
        return params

    def _set_params_to_agent(self, agent: ESAgent, flatten_params: torch.Tensor):

        param_list = self._unflatten_params(flatten_params, self.param_lengths)
        idx = 0
        for name, param in agent.policy.named_parameters():
            if param.requires_grad:
                param.data.copy_(param_list[idx].view(param.shape))
                idx += 1

    def _create_perturbations(self) -> List[ESAgent]:

        perturbations = []
        self.epsilons = []

        mu_agent = self.mu_model.clone()
        self._set_params_to_agent(mu_agent, self.mu_model_flatten_params)
        perturbations.append(mu_agent)

        zero_eps = torch.zeros_like(self.mu_model_flatten_params)
        self.epsilons.append(zero_eps.cpu().numpy())

        theta = self.mu_model_flatten_params.detach().cpu().numpy()
        eps_matrix, meta = self.noise_sampler.sample(
            theta,
            {
                'population_size': self.population_size,
                'sigma': self.sigma_curr,
                'generation': self.generation
            }
        )

        self.current_meta = meta

        for i in range(self.population_size):
            epsilon = eps_matrix[i]
            perturbed_agent, _ = create_perturbed_agent(
                self.mu_model,
                self.mu_model_flatten_params,
                epsilon,
                self.sigma_curr,
                f"{self.mu_model.agent_id}_perturbed_{i}",
                self.param_lengths
            )
            perturbations.append(perturbed_agent)
            self.epsilons.append(epsilon)

        return perturbations

    def evolve(self, init_agent: ESAgent, population: List[ESAgent]) -> ESAgent:

        grad_param_list, grad_stats = self.gradient_estimator.compute_gradient(
            population=population,
            epsilons=self.epsilons,
            sigma=self.sigma_curr,
            meta=self.current_meta
        )

        grad_norm = np.linalg.norm(grad_param_list)
        has_nan = np.any(np.isnan(grad_param_list))
        has_inf = np.any(np.isinf(grad_param_list))

        device = self.mu_model_flatten_params.device
        self.mu_model_flatten_params.grad = torch.tensor(
            grad_param_list, dtype=torch.float32, device=device
        )

        theta_before = self.mu_model_flatten_params.detach().cpu().numpy()

        self.optimizer.step()

        theta_after = self.mu_model_flatten_params.detach().cpu().numpy()
        step_norm = np.linalg.norm(theta_after - theta_before)

        rewards = np.array([agent.fitness for agent in population[1:]], dtype=np.float32)
        self.noise_sampler.update(
            delta_theta=theta_after - theta_before,
            g=grad_param_list.copy(),
            meta={
                'tags': self.current_meta.get('tags', []),
                'fitnesses': rewards.tolist()
            }
        )

        if self.sigma_curr >= self.sigma_min:
            self.sigma_curr *= self.sigma_decay

        new_agent = self.mu_model.clone()
        self._set_params_to_agent(new_agent, self.mu_model_flatten_params)

        self.sigma_history.append(self.sigma_curr)

        should_log = (self.generation < 20) or (self.generation % 10 == 0)
        if should_log:
            optimizer_state = {
                'sigma': self.sigma_curr,
                'grad_norm': grad_norm,
                'nan_flag': has_nan,
                'inf_flag': has_inf,
                'sigma_match': True,
                'mode': f"vanilla_one_sided",
                'step_norm': step_norm,
            }

            sampler_info = self.noise_sampler.get_info()
            sampler_stats = {
                'M': self.current_meta.get('M', 0),
                **self.current_meta.get('stats', {}),
                **sampler_info,
            }

            all_stats = self.stats_collector.collect(
                generation=self.generation,
                optimizer_state=optimizer_state,
                sampler_stats=sampler_stats,
                gradient_stats=grad_stats
            )

            self.stats_collector.log(all_stats, should_log=True)

        self.generation += 1
        return new_agent

    def __repr__(self):
        return (f"AdamESOptimizer(pop_size={self.population_size}, "
                f"sigma={self.sigma_curr:.4f}, lr={self.learning_rate})")
