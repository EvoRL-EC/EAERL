import copy
import torch
from typing import Any, Dict, Optional
from .base_agent import ESAgentBase
from ..policies.erl_policy import ERLPolicy

class ESAgent(ESAgentBase):

    def __init__(self,
                 agent_id: str = "es_agent",
                 task_dim: int = 3,
                 vm_dim: int = 6,
                 task_emb_dim: int = 16,
                 vm_emb_dim: int = 16,
                 device: str = 'cpu',
                 policy_config: Optional[Dict[str, Any]] = None,
                 init_method: str = 'none',
                 init_kwargs: Optional[Dict[str, Any]] = None):

        super().__init__(agent_id, device)

        if policy_config is None:
            policy_config = {
                'network_type': 'erl',
                'task_dim': task_dim,
                'vm_dim': vm_dim,
                'task_emb_dim': task_emb_dim,
                'vm_emb_dim': vm_emb_dim,
                'device': device
            }
        else:

            policy_config = policy_config.copy()
            policy_config.setdefault('task_dim', task_dim)
            policy_config.setdefault('vm_dim', vm_dim)
            policy_config.setdefault('device', device)

        network_type = policy_config.get('network_type', 'erl')

        if network_type == 'erl':
            self.policy = ERLPolicy(policy_config)
        elif network_type == 'mlp':
            from ..policies.mlp_policy import MLPPolicy
            self.policy = MLPPolicy(policy_config)
        else:
            raise ValueError(f"Unsupported network type: {network_type}. Supported: erl, mlp")

        self.policy.to(device)

        if init_method != 'none':
            init_kwargs = init_kwargs or {}
            self.policy.apply_initialization(init_method, **init_kwargs)

        self.task_dim = task_dim
        self.vm_dim = vm_dim
        self.task_emb_dim = task_emb_dim
        self.vm_emb_dim = vm_emb_dim

        self.policy_config = policy_config.copy() if policy_config else {
            'network_type': 'erl',
            'task_dim': task_dim,
            'vm_dim': vm_dim,
            'task_emb_dim': task_emb_dim,
            'vm_emb_dim': vm_emb_dim,
            'device': device
        }

        self.noise = {}

    def act(self, task_tensor: torch.Tensor, vm_tensor: torch.Tensor, **kwargs):

        if not hasattr(self, '_device_checked'):
            self.policy.eval()
            self._device_checked = True

        device_str = str(self.device).replace(':0', '') if ':0' in str(self.device) else str(self.device)
        task_device_str = str(task_tensor.device).replace(':0', '') if ':0' in str(task_tensor.device) else str(task_tensor.device)
        vm_device_str = str(vm_tensor.device).replace(':0', '') if ':0' in str(vm_tensor.device) else str(vm_tensor.device)

        if task_device_str != device_str:
            task_tensor = task_tensor.to(self.device, non_blocking=True)
        if vm_device_str != device_str:
            vm_tensor = vm_tensor.to(self.device, non_blocking=True)

        with torch.no_grad():
            out = self.policy(task_tensor, vm_tensor)

        if isinstance(out, dict):

            vm_logits = out["vm_logits"]
            vm_idx = int(torch.argmax(vm_logits))
            return vm_idx
        else:

            return int(torch.argmax(out))

    def set_training_mode(self, training: bool = True):

        self._training = training
        if training:
            self.policy.train()
        else:
            self.policy.eval()

    def clone(self) -> 'ESAgent':

        new_agent = ESAgent(
            agent_id=f"{self.agent_id}_clone",
            task_dim=self.task_dim,
            vm_dim=self.vm_dim,
            task_emb_dim=self.task_emb_dim,
            vm_emb_dim=self.vm_emb_dim,
            device=self.device,
            policy_config=self.policy_config,
            init_method='none',
            init_kwargs=None
        )

        new_agent.policy.load_state_dict(copy.deepcopy(self.policy.state_dict()))

        new_agent.policy.to(self.device)

        new_agent.noise = {}

        if hasattr(self, '_training'):
            new_agent._training = self._training
            new_agent.policy.train() if self._training else new_agent.policy.eval()

        return new_agent

    def mutate(self, noise_std: float = 0.025):

        self.noise = {}
        for name, param in self.policy.named_parameters():
            if param.requires_grad:

                noise = torch.randn_like(param) * noise_std

                param.data += noise

                self.noise[name] = noise

        return self

    def reset(self):

        self.fitness = None
        self.makespan = None
        self.noise = {}
        if self.policy is not None:
            self.policy.eval()

    def get_info(self) -> Dict[str, Any]:

        return {
            'agent_id': self.agent_id,
            'task_dim': self.task_dim,
            'vm_dim': self.vm_dim,
            'task_emb_dim': self.task_emb_dim,
            'vm_emb_dim': self.vm_emb_dim,
            'device': self.device,
            'policy_size': sum(p.numel() for p in self.policy.parameters()) if self.policy else 0,
            'fitness': self.fitness,
            'makespan': self.makespan
        }

def compute_policy_size(self) -> int:

        if self.policy is not None:
            return sum(p.numel() for p in self.policy.parameters() if p.requires_grad)
        return 0

def create_es_population(init_agent: ESAgent,
                         size: int = 40,
                         mutate_each: bool = True,
                         noise_std: float = 0.025) -> list:
    population = []
    for i in range(size):
        agent = init_agent.clone()
        agent.agent_id = f"{init_agent.agent_id}_gen{i}"

        if mutate_each:
            agent.mutate(noise_std=noise_std)

        population.append(agent)

    return population
