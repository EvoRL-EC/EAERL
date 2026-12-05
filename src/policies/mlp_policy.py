import torch
import torch.nn as nn
import torch.nn.functional as F
import time
from typing import Dict, Any, Optional
import numpy as np

class MLPPolicy(nn.Module):

    def __init__(self, config: Dict[str, Any]):

        super().__init__()

        task_input_dim = config.get('task_input_dim', 3)
        vm_input_dim = config.get('vm_input_dim', 6)
        hidden_dim = config.get('hidden_dim', 64)
        device = config.get('device', 'cpu')

        self.input_dim = task_input_dim + vm_input_dim
        self.hidden_dim = hidden_dim
        self.task_input_dim = task_input_dim
        self.vm_input_dim = vm_input_dim

        self.fc1 = nn.Linear(self.input_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.fc3 = nn.Linear(self.hidden_dim, 1)

        self.to(device)

        self.policy_stats = {
            'total_forwards': 0,
            'total_inference_time': 0.0,
            'avg_inference_time': 0.0,
            'model_variant': 'mlp'
        }

    def forward(self, task_info: torch.Tensor, vm_infos: torch.Tensor, vm_mask: torch.Tensor = None) -> torch.Tensor:

        start_time = time.time()
        self.policy_stats['total_forwards'] += 1

        if not isinstance(task_info, torch.Tensor):
            task_info = torch.tensor(task_info, dtype=torch.float32)
        if not isinstance(vm_infos, torch.Tensor):
            vm_infos = torch.tensor(vm_infos, dtype=torch.float32)

        device = next(self.parameters()).device
        task_info = task_info.to(device)
        vm_infos = vm_infos.to(device)

        if task_info.dim() == 1:
            task_info = task_info.unsqueeze(0)
        if vm_infos.dim() == 2:
            vm_infos = vm_infos.unsqueeze(0)

        batch_size, num_vms, vm_dim = vm_infos.shape

        task_expanded = task_info.unsqueeze(1).expand(-1, num_vms, -1)

        combined_features = torch.cat([task_expanded, vm_infos], dim=-1)

        combined_flat = combined_features.view(-1, self.input_dim)

        x = torch.tanh(self.fc1(combined_flat))
        x = torch.tanh(self.fc2(x))
        x = self.fc3(x)

        vm_logits = x.view(batch_size, num_vms)

        forward_time = time.time() - start_time
        self.policy_stats['total_inference_time'] += forward_time
        self.policy_stats['avg_inference_time'] = (
            self.policy_stats['total_inference_time'] / self.policy_stats['total_forwards']
        )

        return vm_logits

    def get_action(self, state, **kwargs):

        if isinstance(state, dict):
            task_info = state.get('task_features')
            vm_infos = state.get('vm_features')
        else:

            task_info, vm_infos = state

        with torch.no_grad():
            vm_logits = self.forward(task_info, vm_infos)
            vm_probs = F.softmax(vm_logits, dim=-1)
            vm_idx = torch.argmax(vm_probs, dim=-1).item()

        return vm_idx

    def _apply_column_normalization(self, std=1.0):

        for param in self.parameters():
            if param.requires_grad and param.dim() >= 2:
                shape = param.shape

                out = np.random.randn(*shape).astype(np.float32)

                if param.dim() == 2:

                    out *= std / np.sqrt(np.square(out).sum(axis=0, keepdims=True))
                else:

                    axes = tuple(range(param.dim() - 1))
                    out *= std / np.sqrt(np.square(out).sum(axis=axes, keepdims=True))

                param.data = torch.from_numpy(out)

            elif param.requires_grad and param.dim() == 1:

                param.data.fill_(0.0)

    def _apply_xavier_initialization(self):

        for param in self.parameters():
            if param.requires_grad:
                if param.dim() >= 2:
                    torch.nn.init.xavier_uniform_(param.data)
                elif param.dim() == 1:
                    param.data.fill_(0.0)

    def _apply_pytorch_default_initialization(self):

        pass

    def apply_initialization(self, init_method='column_norm', **kwargs):

        if init_method == 'column_norm':
            std = kwargs.get('std', 1.0)
            self._apply_column_normalization(std)
        elif init_method == 'xavier':
            self._apply_xavier_initialization()
        elif init_method == 'pytorch_default':
            self._apply_pytorch_default_initialization()
        elif init_method == 'none':

            pass
        else:
            raise ValueError(f"未知的初始化方法: {init_method}")
