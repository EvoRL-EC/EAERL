import random

import numpy as np
import torch

seed = 42
# for seed in (69283, 69922, 92648, 67083, 94126, 8575, 27740, 42694, 99050, 38279):
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)

alpha = 0.5
# alpha = (0.2, 0.5, 0.8)

noise_std = 0.025
# noise_std = (0.025, 0.05, 0.10)

learning_rate = 0.01
# learning_rate = (0.0025, 0.005, 0.01)

environment = {'seed': 42,
 'workflow_num': 30,
 'workflow_scale': 'small',
 'device': 'cpu',
 'deadline_factor': 0.9,
 'poisson_lambda': 0.2,
 'qoe_energy_weight': 0.5,
 'qoe_delay_weight': 0.5}

es = {'population_size': 50,
 'generations': 300,
 'noise_std': 0.025,
 'learning_rate': 0.01,
 'sigma_decay': 0.999,
 'use_preference_ranking': False,
 'log_profile': 'prod',
 'sampling': {'mode': 'vanilla'},
 'gradient': {'mode': 'one_sided'}}

policy = {'network_type': 'erl',
 'task_dim': 3,
 'vm_dim': 6,
 'd_model': 16,
 'num_heads': 2,
 'num_layers': 2,
 'd_ff': 64,
 'init_method': 'pytorch_default',
 'init_kwargs': {}}
