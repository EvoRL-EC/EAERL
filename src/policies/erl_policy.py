import torch
import torch.nn as nn
from typing import Dict, Any
import torch.nn as nn
import time

class ERLEncoder(nn.Module):

    def __init__(self, task_fea_size: int, vm_fea_size: int, output_size: int = 1,
                 d_model: int = 16, num_heads: int = 2, num_en_layers: int = 2,
                 d_ff: int = 64, dropout: float = 0.1):
        super().__init__()

        self.task_fea_size = task_fea_size
        self.vm_fea_size = vm_fea_size
        self.d_model = d_model
        self.output_size = output_size

        self.task_embedding = nn.Sequential(
            nn.Linear(task_fea_size, d_model)
        )
        self.task_feature_enhance = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.ReLU(),
            nn.Linear(2 * d_model, d_model)
        )

        self.vm_embedding = nn.Sequential(
            nn.Linear(vm_fea_size, d_model)
        )

        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model, num_heads, d_ff, dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            self.encoder_layer, num_en_layers
        )

        self.priority = nn.Sequential(
            nn.Linear(2 * d_model, 4 * d_model),
            nn.ReLU(),
            nn.Linear(4 * d_model, 4 * d_model),
            nn.ReLU(),
            nn.Linear(4 * d_model, output_size)
        )

        self.device = torch.device('cpu')

        self.forward_stats = {
            'total_forwards': 0,
            'total_time': 0.0,
            'avg_time': 0.0
        }

    def forward(self, task_info: torch.Tensor, vm_info: torch.Tensor) -> torch.Tensor:

        start_time = time.time()
        self.forward_stats['total_forwards'] += 1

        if task_info.dim() == 2:
            task_info = task_info.unsqueeze(1)
        if vm_info.dim() == 2:
            vm_info = vm_info.unsqueeze(0)

        task_info = task_info.to(self.device)
        vm_info = vm_info.to(self.device)

        batch_size = task_info.size(0)
        num_vms = vm_info.size(1)

        task_embedded = self.task_embedding(task_info)
        task_feature_enhance = self.task_feature_enhance(task_embedded)

        vm_embedded = self.vm_embedding(vm_info)

        task_expanded = task_feature_enhance.expand(-1, num_vms, -1)

        vm_encoded = self.transformer_encoder(vm_embedded)

        concatenation_features = torch.cat((vm_encoded, task_expanded), dim=-1)

        hidden1 = self.priority[0](concatenation_features)
        hidden1 = self.priority[1](hidden1)

        hidden2 = self.priority[2](hidden1)
        hidden2 = self.priority[3](hidden2)

        priority = self.priority[4](hidden2)

        forward_time = time.time() - start_time
        self.forward_stats['total_time'] += forward_time
        self.forward_stats['avg_time'] = self.forward_stats['total_time'] / self.forward_stats['total_forwards']

        return priority.squeeze(-1)

    def get_performance_stats(self) -> Dict[str, Any]:

        return self.forward_stats.copy()

    def to(self, device):

        super().to(device)
        self.device = device
        return self

class ERLPolicy(nn.Module):

    def __init__(self, config: Dict[str, Any]):

        task_input_dim = config.get('task_input_dim', 3)
        vm_input_dim = config.get('vm_input_dim', 6)
        d_model = config.get('d_model', 16)
        num_heads = config.get('num_heads', 2)
        num_layers = config.get('num_layers', 2)
        d_ff = config.get('d_ff', 64)
        dropout = config.get('dropout', 0.1)
        device = config.get('device', 'cpu')

        policy_config = {
            'name': 'erl_policy',
            'task_input_dim': task_input_dim,
            'vm_input_dim': vm_input_dim,
            'd_model': d_model,
            'num_heads': num_heads,
            'device': device
        }
        policy_config.update(config)

        super().__init__()

        self.encoder = ERLEncoder(
            task_input_dim, vm_input_dim, output_size=1,
            d_model=d_model, num_heads=num_heads, num_en_layers=num_layers,
            d_ff=d_ff, dropout=dropout
        )

        self.to(device)

        self.policy_stats = {
            'total_forwards': 0,
            'total_inference_time': 0.0,
            'avg_inference_time': 0.0,
            'model_variant': 'basic'
        }

    def _apply_column_normalization(self, std=1.0):

        import numpy as np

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

        import math
        for module in self.modules():
            if isinstance(module, torch.nn.Linear):

                torch.nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
                if module.bias is not None:
                    fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(module.weight)
                    bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
                    torch.nn.init.uniform_(module.bias, -bound, bound)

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

    def forward(self, task_info: torch.Tensor, vm_infos: torch.Tensor,
                vm_mask: torch.Tensor = None) -> torch.Tensor:

        start_time = time.time()
        self.policy_stats['total_forwards'] += 1

        if not isinstance(task_info, torch.Tensor):
            task_info = torch.tensor(task_info, dtype=torch.float32)
        if not isinstance(vm_infos, torch.Tensor):
            vm_infos = torch.tensor(vm_infos, dtype=torch.float32)

        task_info = task_info.to(self.device)
        vm_infos = vm_infos.to(self.device)

        if task_info.dim() == 1:
            task_info = task_info.unsqueeze(0)
        if vm_infos.dim() == 2:
            vm_infos = vm_infos.unsqueeze(0)

        vm_logits = self.encoder(task_info, vm_infos)
        vm_logits = vm_logits.squeeze(-1)

        forward_time = time.time() - start_time
        self.policy_stats['total_inference_time'] += forward_time
        self.policy_stats['avg_inference_time'] = (
            self.policy_stats['total_inference_time'] / self.policy_stats['total_forwards']
        )

        return vm_logits

    def get_action(self, state, **kwargs):

        if isinstance(state, dict):
            task_info = state.get('task_info', [])
            vm_infos = state.get('vm_infos', [])

        else:

            raise ValueError("ERL Policy expects state as dict with 'task_info', 'vm_infos' keys")

        task_info = torch.tensor(task_info, dtype=torch.float32).unsqueeze(0)
        vm_infos = torch.tensor(vm_infos, dtype=torch.float32).unsqueeze(0)

        task_info = task_info.to(self.device)
        vm_infos = vm_infos.to(self.device)

        with torch.no_grad():

            vm_logits = self.forward(task_info, vm_infos)
            vm_probs = torch.softmax(vm_logits, dim=-1)
            vm_idx = torch.argmax(vm_probs, dim=-1).item()

        return vm_idx

    def forward_clean(self, task_info: torch.Tensor, vm_infos: torch.Tensor) -> torch.Tensor:

        start_time = time.time()
        self.policy_stats['total_forwards'] += 1

        if not isinstance(task_info, torch.Tensor):
            task_info = torch.tensor(task_info, dtype=torch.float32)
        if not isinstance(vm_infos, torch.Tensor):
            vm_infos = torch.tensor(vm_infos, dtype=torch.float32)

        task_info = task_info.to(self.device)
        vm_infos = vm_infos.to(self.device)

        if task_info.dim() == 1:
            task_info = task_info.unsqueeze(0)
        if vm_infos.dim() == 2:
            vm_infos = vm_infos.unsqueeze(0)

        vm_logits = self.encoder(task_info, vm_infos)
        vm_logits = vm_logits.squeeze(-1)

        forward_time = time.time() - start_time
        self.policy_stats['total_inference_time'] += forward_time
        self.policy_stats['avg_inference_time'] = (
            self.policy_stats['total_inference_time'] / self.policy_stats['total_forwards']
        )

        return vm_logits

    def select_action(self, state):

        return self.get_action(state)

    def get_stats(self) -> Dict[str, Any]:

        stats = self.policy_stats.copy()
        stats['num_parameters'] = self.get_num_parameters()
        return stats

    def reset_stats(self):

        self.policy_stats = {
            'total_forwards': 0,
            'total_inference_time': 0.0,
            'avg_inference_time': 0.0,
            'model_variant': 'basic'
        }

    def get_num_parameters(self) -> int:

        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def to(self, device):

        super().to(device)
        self.device = device
        if hasattr(self, 'encoder'):
            self.encoder.to(device)
        return self

def create_erl_policy(config: Dict[str, Any]) -> ERLPolicy:

    return ERLPolicy(config)
