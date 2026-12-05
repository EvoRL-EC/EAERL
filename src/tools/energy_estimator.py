import math
import numpy as np
from typing import Dict, Any, Union
from functools import lru_cache
import json
import os

try:
    from numba import njit, vectorize
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    def njit(func):
        return func

def _load_energy_params():

    config_path = os.path.join(os.path.dirname(__file__), '..', '..', 'configs', 'simulation_params.json')
    try:
        with open(config_path, 'r') as f:
            params = json.load(f)
            return params.get('energy', {})
    except (FileNotFoundError, json.JSONDecodeError):
        return {}

_ENERGY_PARAMS = _load_energy_params()

class OptimizedEnergyEstimator:

    def __init__(self, upload_power=1.0, download_rx_power=0.5,
                 upload_tx_power=None,
                 bandwidth=10e6,
                 noise_thermal=None,
                 noise_interference=None,
                 path_loss_exp=None,
                 kappa=None,
                 calibration_alpha=1.0):

        self.upload_tx_power = upload_tx_power if upload_tx_power is not None else _ENERGY_PARAMS.get('upload_tx_power', 0.2)
        self.noise_thermal = noise_thermal if noise_thermal is not None else _ENERGY_PARAMS.get('noise_thermal', 1e-13)
        self.noise_interference = noise_interference if noise_interference is not None else _ENERGY_PARAMS.get('noise_interference', 3e-10)
        self.path_loss_exp = path_loss_exp if path_loss_exp is not None else _ENERGY_PARAMS.get('path_loss_exp_default', 4)
        self.kappa = kappa if kappa is not None else _ENERGY_PARAMS.get('kappa', 1e-28)

        self.upload_power = upload_power
        self.download_rx_power = download_rx_power
        self.bandwidth = bandwidth
        self.calibration_alpha = calibration_alpha

        self.edge_bs_tx_power = _ENERGY_PARAMS.get('edge_bs_tx_power', 10.0)
        self.cloud_bs_tx_power = _ENERGY_PARAMS.get('cloud_bs_tx_power', 40.0)

        self.cloud_backhaul_delay = _ENERGY_PARAMS.get('cloud_backhaul_delay', 0.1)

        self.noise_total = (noise_thermal or 0) + (noise_interference or 0)
        self.log2_factor = 1.0 / math.log(2)

        self.compute_stats = {
            'total_computations': 0,
            'cache_hits': 0,
            'vectorized_ops': 0
        }

    @lru_cache(maxsize=1000)
    def transmission_rate_cached(self, distance: float, bandwidth: float,
                                noise_total: float = None, path_loss_exp: float = None) -> float:

        if noise_total is None:
            noise_total = self.noise_total
        if path_loss_exp is None:
            path_loss_exp = self.path_loss_exp

        return self._transmission_rate_numba(
            distance, self.upload_tx_power, noise_total,
            bandwidth, path_loss_exp
        )

    @staticmethod
    @njit
    def _transmission_rate_numba(distance: float, upload_power: float,
                                noise_total: float, bandwidth: float,
                                path_loss_exp: float) -> float:

        g = distance ** (-path_loss_exp)
        snr = upload_power * g / noise_total
        return bandwidth * math.log2(1 + snr)

    def transmission_rate_ul(self, distance: float, bandwidth: float = None,
                            noise_total: float = None, path_loss_exp: float = None) -> float:

        if bandwidth is None:
            bandwidth = self.bandwidth
        if noise_total is None:
            noise_total = self.noise_total
        if path_loss_exp is None:
            path_loss_exp = self.path_loss_exp

        g = distance ** (-path_loss_exp)
        snr = self.upload_tx_power * g / noise_total
        return bandwidth * math.log2(1 + snr)

    def transmission_rate_dl(self, distance: float, bandwidth: float = None,
                            bs_tx_power: float = None, noise_total: float = None,
                            path_loss_exp: float = None) -> float:

        if bandwidth is None:
            bandwidth = self.bandwidth
        if bs_tx_power is None:
            raise ValueError("Base station transmit power must be provided for downlink rate calculation")
        if noise_total is None:
            noise_total = self.noise_total
        if path_loss_exp is None:
            path_loss_exp = self.path_loss_exp

        g = distance ** (-path_loss_exp)
        snr = bs_tx_power * g / noise_total
        return bandwidth * math.log2(1 + snr)

    def transmission_rate_vectorized(self, distances: np.ndarray, bandwidth: float = None,
                                  noise_total: float = None, path_loss_exp: float = None) -> np.ndarray:

        self.compute_stats['vectorized_ops'] += 1

        if bandwidth is None:
            bandwidth = self.bandwidth
        if noise_total is None:
            noise_total = self.noise_total
        if path_loss_exp is None:
            path_loss_exp = self.path_loss_exp

        if HAS_NUMBA:
            return self._transmission_rate_vectorized_numba(
                distances, self.upload_tx_power, noise_total,
                bandwidth, path_loss_exp
            )
        else:

            g = distances ** (-path_loss_exp)
            snr = self.upload_tx_power * g / noise_total
            return bandwidth * np.log2(1 + snr)

    @staticmethod
    @njit
    def _transmission_rate_vectorized_numba(distances: np.ndarray, upload_power: float,
                                          noise_total: float, bandwidth: float,
                                          path_loss_exp: float) -> np.ndarray:

        result = np.empty_like(distances)
        for i in range(distances.shape[0]):
            g = distances[i] ** (-path_loss_exp)
            snr = upload_power * g / noise_total
            result[i] = bandwidth * math.log2(1 + snr)
        return result

    @staticmethod
    @njit
    def compute_local_energy_from_cycles_numba(task_cycles: float, freq: float,
                                             kappa: float, calibration_alpha: float) -> float:

        return calibration_alpha * kappa * freq ** 2 * task_cycles

    def estimate_local_power(self, task_computation_cycles: float) -> float:

        freq = 2.5e9
        exec_time = task_computation_cycles / freq
        exec_energy = self.compute_local_energy_from_cycles_numba(
            task_computation_cycles, freq, self.kappa, self.calibration_alpha
        )

        return exec_energy / exec_time if exec_time > 0 else 0

    def compute_upload_vectorized(self, data_sizes: np.ndarray,
                                 distances: np.ndarray) -> tuple:

        self.compute_stats['total_computations'] += len(data_sizes)

        rates = self.transmission_rate_vectorized(distances)
        times = data_sizes / rates
        energies = self.upload_power * times

        return times, energies

    def compute_download_vectorized(self, data_sizes: np.ndarray,
                                   distances: np.ndarray) -> tuple:

        self.compute_stats['total_computations'] += len(data_sizes)

        rates = self.transmission_rate_vectorized(distances)
        times = data_sizes / rates
        energies = self.download_rx_power * times

        return times, energies

    def compute_all(self, task, vm, now):

        self.compute_stats['total_computations'] += 1

        task_computation = task.computation_cycles
        exec_time = task_computation / vm.capacity

        if vm.vm_type == "cloud":
            exec_time += self.cloud_backhaul_delay

        if vm.vm_type == "local":
            upload_time = download_time = upload_energy = download_energy = 0.0

            exec_time = task.computation_cycles / vm.capacity
            exec_energy = self.compute_local_energy_from_cycles_numba(
                task.computation_cycles, vm.capacity, self.kappa, self.calibration_alpha
            )
        else:

            vm_noise_total = getattr(vm, 'sigma2', self.noise_total)
            vm_path_loss_exp = getattr(vm, 'path_loss_exp', self.path_loss_exp)

            ul_rate = self.transmission_rate_ul(
                vm.distance, vm.bandwidth, vm_noise_total, vm_path_loss_exp
            )
            upload_time = task.upload_size / ul_rate
            upload_energy = self.upload_power * upload_time

            if vm.vm_type == "edge":
                dl_rate = self.transmission_rate_dl(
                    vm.distance, vm.bandwidth, self.edge_bs_tx_power,
                    vm_noise_total, vm_path_loss_exp
                )
            elif vm.vm_type == "cloud":
                dl_rate = self.transmission_rate_dl(
                    vm.distance, vm.bandwidth, self.cloud_bs_tx_power,
                    vm_noise_total, vm_path_loss_exp
                )
            else:

                dl_rate = self.transmission_rate_cached(
                    vm.distance, vm.bandwidth, vm_noise_total, vm_path_loss_exp
                )

            download_time = task.download_size / dl_rate
            download_energy = self.download_rx_power * download_time
            exec_energy = 0.0

        return {
            'exec_time': exec_time,
            'upload_time': upload_time,
            'download_time': download_time,
            'exec_energy': exec_energy,
            'upload_energy': upload_energy,
            'download_energy': download_energy,
            'total_energy': exec_energy + upload_energy + download_energy
        }

    def compute_all_batch(self, task, vms: list, now: float) -> Dict[str, list]:

        n_vms = len(vms)
        if n_vms == 0:
            return {
                'exec_times': [], 'upload_times': [], 'download_times': [],
                'exec_energies': [], 'upload_energies': [], 'download_energies': [],
                'total_energies': []
            }

        self.compute_stats['total_computations'] += n_vms
        self.compute_stats['vectorized_ops'] += 1

        task_computation = task.computation_cycles

        results = {
            'exec_times': [],
            'upload_times': [],
            'download_times': [],
            'exec_energies': [],
            'upload_energies': [],
            'download_energies': [],
            'total_energies': [],
            'vm_ids': []
        }

        capacity_list = []
        distance_list = []
        bandwidth_list = []
        noise_list = []
        path_loss_list = []
        vm_type_list = []
        vm_id_list = []

        for vm in vms:
            capacity_list.append(vm.capacity)
            distance_list.append(vm.distance)
            bandwidth_list.append(vm.bandwidth)
            noise_list.append(getattr(vm, 'sigma2', self.noise_total))
            path_loss_list.append(getattr(vm, 'path_loss_exp', self.path_loss_exp))
            vm_type_list.append(vm.vm_type)
            vm_id_list.append(vm.vm_id)

        capacities = np.array(capacity_list)
        distances = np.array(distance_list)

        exec_times = task_computation / capacities

        for i, vm_type in enumerate(vm_type_list):
            if vm_type == "cloud":
                exec_times[i] += self.cloud_backhaul_delay

        for i in range(n_vms):
            vm_type = vm_type_list[i]
            distance = distances[i]
            capacity = capacities[i]
            bandwidth = bandwidth_list[i]
            noise_total = noise_list[i]
            path_loss_exp = path_loss_list[i]

            if vm_type == "local":
                upload_time = download_time = 0.0
                upload_energy = download_energy = 0.0
                exec_time = task_computation / capacity
                exec_energy = self.compute_local_energy_from_cycles_numba(
                    task_computation, capacity, self.kappa, self.calibration_alpha
                )
            else:
                ul_rate = self.transmission_rate_ul(
                    distance, bandwidth, noise_total, path_loss_exp
                )
                upload_time = task.upload_size / ul_rate
                upload_energy = self.upload_power * upload_time

                if vm_type == "edge":
                    bs_tx_power = self.edge_bs_tx_power
                elif vm_type == "cloud":
                    bs_tx_power = self.cloud_bs_tx_power
                else:
                    bs_tx_power = self.upload_tx_power

                dl_rate = self.transmission_rate_dl(
                    distance, bandwidth, bs_tx_power, noise_total, path_loss_exp
                )
                download_time = task.download_size / dl_rate
                download_energy = self.download_rx_power * download_time
                exec_energy = 0.0
                exec_time = exec_times[i]

            results['exec_times'].append(exec_time)
            results['upload_times'].append(upload_time)
            results['download_times'].append(download_time)
            results['exec_energies'].append(exec_energy)
            results['upload_energies'].append(upload_energy)
            results['download_energies'].append(download_energy)
            results['total_energies'].append(exec_energy + upload_energy + download_energy)
            results['vm_ids'].append(vm_id_list[i])

        return results

    def get_performance_stats(self) -> Dict[str, Any]:

        return self.compute_stats.copy()

    def clear_cache(self):

        self.transmission_rate_cached.cache_clear()

