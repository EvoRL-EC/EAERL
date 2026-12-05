import numpy as np
import random
import math
import json
import os

def _load_vm_params():

    config_path = os.path.join(os.path.dirname(__file__), '..', '..', 'configs', 'simulation_params.json')
    try:
        with open(config_path, 'r') as f:
            params = json.load(f)
            return params.get('vm', {})
    except (FileNotFoundError, json.JSONDecodeError):
        return {}

_VM_PARAMS = _load_vm_params()

def build_fog_cloud_vm_types(num_local=1, num_edge=5, num_cloud=1):
    vm_types = {}

    local_config = _VM_PARAMS.get('local', {})
    edge_config = _VM_PARAMS.get('edge', {})
    cloud_config = _VM_PARAMS.get('cloud', {})

    total_randoms_needed = num_local + num_edge * 5 + num_cloud * 5
    random_pool = [random.random() for _ in range(total_randoms_needed)]
    idx = 0

    for i in range(num_local):
        default_capacity = local_config.get('default_capacity', 3.0e9)

        vm_types["local"] = {
            "capacity": default_capacity,
            "type": "local",
            "bandwidth": float('inf'),
            "distance": 0.0,
            "sigma2": 1e-11,
            "description": "本地设备-默认模式(3.0GHz)"
        }

        idx += 1

    for i in range(num_edge):
        bandwidth_min = edge_config.get('bandwidth_min', 10e6)
        bandwidth_max = edge_config.get('bandwidth_max', 20e6)
        bandwidth = (bandwidth_min/1e6 + random_pool[idx] * (bandwidth_max - bandwidth_min)/1e6) * 1e6
        idx += 1

        capacity_min = edge_config.get('capacity_min', 3.0e9)
        capacity_max = edge_config.get('capacity_max', 5.0e9)
        pa = (capacity_min + random_pool[idx] * (capacity_max - capacity_min))
        idx += 1

        distance_min = edge_config.get('distance_min', 150)
        distance_max = edge_config.get('distance_max', 250)
        distance = distance_min + random_pool[idx] * (distance_max - distance_min)
        idx += 1

        vm_types[f"edge_{i}"] = {
            "capacity": pa,
            "type": "edge",
            "bandwidth": bandwidth,
            "distance": distance,
            "sigma2": edge_config.get('sigma2', 1.0e-10),
            "path_loss_exp": edge_config.get('path_loss_exp', 3.6)
        }

    for i in range(num_cloud):
        bandwidth = cloud_config.get('bandwidth', 40e6)
        rand = random_pool[idx]
        idx += 1

        capacity_min = cloud_config.get('capacity_min', 15.0e9)
        capacity_max = cloud_config.get('capacity_max', 30.0e9)
        pa = (capacity_min + random_pool[idx] * (capacity_max - capacity_min))
        idx += 1

        distance_min = cloud_config.get('distance_min', 1000)
        distance_max = cloud_config.get('distance_max', 1200)
        if rand < 0.5:
            distance = distance_min + random_pool[idx] * (distance_max - distance_min) / 2
        else:
            distance = (distance_min + distance_max) / 2 + random_pool[idx] * (distance_max - distance_min) / 2
        idx += 1

        vm_types[f"cloud_{i}"] = {
            "capacity": pa,
            "type": "cloud",
            "bandwidth": bandwidth,
            "distance": distance,
            "sigma2": cloud_config.get('sigma2', 6.0e-11),
            "path_loss_exp": cloud_config.get('path_loss_exp', 3.2),
            "description": "近云/私有云节点"
        }

    return vm_types
