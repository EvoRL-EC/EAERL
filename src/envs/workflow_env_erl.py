import heapq
import numpy as np
from ..resources.workflow_instance import Workflow
from ..resources.vm_instance import VMInstance
from ..resources.enums import TaskStatus
from ..tools.energy_estimator import OptimizedEnergyEstimator

class Event:
    def __init__(self, time, event_type, payload=None):
        self.time = round(time, 3)
        self.event_type = event_type
        self.payload = payload

    def __lt__(self, other):
        return self.time < other.time

class EventManager:
    def __init__(self, time_tolerance=1e-3):
        self.event_queue = []
        heapq.heapify(self.event_queue)
        self.time_tolerance = time_tolerance

    def register_event(self, time, event_type, payload=None):
        event = Event(time, event_type, payload)
        heapq.heappush(self.event_queue, event)

    def register_events_batch(self, events):

        for time, event_type, payload in events:
            self.event_queue.append(Event(time, event_type, payload))
        heapq.heapify(self.event_queue)

    def has_event(self):
        return len(self.event_queue) > 0

    def next_event_time(self):
        return self.event_queue[0].time if self.event_queue else None

    def pop_next_event(self):
        return heapq.heappop(self.event_queue) if self.event_queue else None

    def clear(self):
        self.event_queue.clear()

FOGCLOUD_ENV_EXCLUDED_PARAMS = frozenset([
    'seed', 'eval_episodes', 'device', 'poisson_lambda',
    'workflow_num', 'workflow_scale', '_comment_workflow_scale',
    '_comment_qoe_weights', 'use_optimization', 'max_steps_per_episode',
    'deadline_factor', 'ddl_range', 'num_workflows'
])

DEFAULT_QOE_ENERGY_WEIGHT = 0.2
DEFAULT_QOE_DELAY_WEIGHT = 0.8

def filter_env_config(env_config: dict) -> dict:

    return {k: v for k, v in env_config.items() if k not in FOGCLOUD_ENV_EXCLUDED_PARAMS}

class FogCloudWorkflowEnv:

    def __init__(self, vm_types, workflow_set, event_driven=True, buffer_capacity=10000,
                 qoe_energy_weight=DEFAULT_QOE_ENERGY_WEIGHT, qoe_delay_weight=DEFAULT_QOE_DELAY_WEIGHT,
                 use_incremental_update=True,
                 use_batch_compute=True):

        self.vm_types = vm_types
        self.workflow_set = workflow_set
        self.event_driven = event_driven
        self.energy_estimator = OptimizedEnergyEstimator()
        self.event_manager = EventManager() if event_driven else None
        self.use_incremental_update = use_incremental_update
        self.use_batch_compute = use_batch_compute

        self.qoe_energy_weight = qoe_energy_weight
        self.qoe_delay_weight = qoe_delay_weight

        self.reset()

    def reset(self):
        self.time = 0
        self.vm_counter = 0
        self.vm_pool = []
        self.vm_pool_dict = {}
        self.running_vm = []
        self.running_workflows = []
        self.arrival_times = []
        self.future_workflows = list(self.workflow_set)
        self.task_queue = []
        self.total_cost = 0.0
        self.done = False
        self.task_to_workflow = {}

        self._last_task = None
        self._last_task_energy_cache = {}

        for vm_type_name, config in self.vm_types.items():

            vm = VMInstance(
                vm_id=vm_type_name,
                vm_type=config['type'],
                capacity=config['capacity'],
                start_time=None,
                distance=config['distance'],
                sigma2=config['sigma2'],
                env=self,
                bandwidth=config['bandwidth'],
                path_loss_exp=config.get('path_loss_exp', 4)
            )

            self.vm_pool.append(vm)
            self.vm_pool_dict[vm.vm_id] = vm

        if self.event_driven:
            self.event_manager.clear()

            events = [(wf['arrival_time'], 'workflow_arrival', wf) for wf in self.future_workflows]
            self.event_manager.register_events_batch(events)
        else:
            self._spawn_new_workflows()

        self._update_ready_tasks()

    def step(self, task, action_vm):

        vm = action_vm
        task.scheduled = True
        task.assigned_vm = vm.vm_id

        energy_info = (
            self._last_task_energy_cache.get(vm.vm_id)
            if self._last_task is task and vm.vm_id in self._last_task_energy_cache
            else self.energy_estimator.compute_all(task, vm, now=self.time)
        )
        task.upload_time = energy_info['upload_time']
        task.download_time = energy_info['download_time']
        task.exec_time = energy_info['exec_time']
        task.upload_energy = energy_info['upload_energy']
        task.download_energy = energy_info['download_energy']
        task.exec_energy = energy_info['exec_energy']

        if vm.vm_type == "local":
            vm.assign_task(task, self.time)
            vm.update(self.time)
            task.status = TaskStatus.EXECUTING
        else:
            self.event_manager.register_event(
                time=self.time + task.upload_time,
                event_type='task_upload_finish',
                payload={'task': task, 'vm': vm}
            )
            task.status = TaskStatus.UPLOADING
            vm.uploading_queue.append(task)

        self._update_ready_tasks()

        return vm

    def advance_time(self):
        if not self.event_driven or not self.event_manager.has_event():
            return self.time

        event = self.event_manager.pop_next_event()
        self.time = event.time

        if event.event_type == 'workflow_arrival':
            self._spawn_new_workflows(event.payload)
            self.arrival_times.append(self.time)

        elif event.event_type == 'task_upload_finish':
            task = event.payload['task']
            vm = event.payload['vm']
            vm.uploading_queue.remove(task)
            vm.assign_task(task, self.time)

            vm.update(self.time)

        elif event.event_type == 'task_finish':
            task = event.payload
            vm = self.vm_pool_dict.get(task.assigned_vm)

            if vm.vm_type == "local":
                task.mark_finished(self.time)
                if self.use_incremental_update and task.task_id in self.task_to_workflow:
                    wf = self.task_to_workflow[task.task_id]
                    wf.mark_task_completed(task.task_id)
            else:
                download_time = task.download_time
                self.event_manager.register_event(
                    time=self.time + download_time,
                    event_type='task_download_finish',
                    payload=task
                )
                task.status = TaskStatus.DOWNLOADING

            vm.update(self.time)

        elif event.event_type == 'task_download_finish':
            task = event.payload
            task.mark_finished(self.time)
            if self.use_incremental_update and task.task_id in self.task_to_workflow:
                wf = self.task_to_workflow[task.task_id]
                wf.mark_task_completed(task.task_id)

        self._update_ready_tasks()

    def register_task_end_event(self, end_time, task):
        if self.event_driven:
            self.event_manager.register_event(
                time=end_time,
                event_type='task_finish',
                payload=task
            )

    def _spawn_new_workflows(self, specific_wf=None):
        if specific_wf:
            if specific_wf in self.future_workflows:
                self.future_workflows.remove(specific_wf)
            workflows = [specific_wf]
        else:
            workflows = [w for w in self.future_workflows if w['arrival_time'] <= self.time + 1e-3]
            for w in workflows:
                self.future_workflows.remove(w)

        for wf in workflows:
            workflow = Workflow(
                workflow_id=wf['id'],
                dag_structure=wf['dag'],
                task_sizes=wf['task_sizes'],
                upload_sizes=wf['upload_sizes'],
                download_sizes=wf['download_sizes'],
                total_size=wf['total_size'],
                arrival_time=wf['arrival_time'],
                deadline_factor=wf['deadline_factor'],
                task_computations=wf.get('task_computations', None)
            )
            self.running_workflows.append(workflow)

            for task_id in workflow.task_dict:
                self.task_to_workflow[task_id] = workflow

    def _update_ready_tasks(self):

        self.task_queue.clear()

        if self.use_incremental_update:

            for wf in self.running_workflows:
                wf.update_task_readiness_incremental(current_time=self.time)

                self.task_queue.extend([t for t in wf.get_ready_tasks() if not t.scheduled])
        else:

            for wf in self.running_workflows:
                wf.update_task_readiness(current_time=self.time)
                self.task_queue.extend([t for t in wf.get_ready_tasks() if not t.scheduled])

    def _estimate_arrival_rate(self, current_time, window_size=100):
        start_time = current_time - window_size
        arrivals = [t for t in self.arrival_times if start_time <= t < current_time]
        return len(arrivals) / window_size if window_size > 0 else 0.0

    def _get_state(self):
        if not self.task_queue:
            self._last_task = None
            self._last_task_energy_cache.clear()
            return None

        task = self.task_queue[0]
        wf = self.task_to_workflow.get(task.task_id)

        task_info = np.array([
            len(task.successors),
            wf.get_completion_ratio(),
            self._estimate_arrival_rate(self.time)
        ], dtype=np.float16).reshape(1, -1)

        candidate_vms = self.vm_pool
        n_vms = len(candidate_vms)

        vm_raw_features = np.zeros((n_vms, 6), dtype=np.float32)

        if self.use_batch_compute and hasattr(self.energy_estimator, 'compute_all_batch'):
            batch_results = self.energy_estimator.compute_all_batch(task, candidate_vms, self.time)
            energy_infos = []
            for i in range(n_vms):
                energy_infos.append({
                    'exec_time': batch_results['exec_times'][i],
                    'upload_time': batch_results['upload_times'][i],
                    'download_time': batch_results['download_times'][i],
                    'exec_energy': batch_results['exec_energies'][i],
                    'upload_energy': batch_results['upload_energies'][i],
                    'download_energy': batch_results['download_energies'][i],
                    'total_energy': batch_results['total_energies'][i],
                })
            self._last_task_energy_cache = {
                batch_results['vm_ids'][i]: energy_infos[i] for i in range(n_vms)
            }
        else:
            energy_infos = [
                self.energy_estimator.compute_all(task, vm, now=self.time)
                for vm in candidate_vms
            ]
            self._last_task_energy_cache = {}

        for i, (vm, info) in enumerate(zip(candidate_vms, energy_infos)):
            eat = vm.get_estimated_ready_time(self.time)
            vm_raw_features[i] = [
                max(0.0, eat - self.time),
                info['exec_time'],
                info['upload_energy'],
                info['download_energy'],
                info['exec_energy'],
                1.0 if (info['exec_time'] + eat) <= task.deadline else 0.0,
            ]

        self._last_task = task

        return task_info, vm_raw_features

    def compute_episode_reward(self, verbose=False):

        total_energy = 0.0
        total_delay = 0.0

        for wf in self.running_workflows:
            for task in wf.task_dict.values():
                total_energy += getattr(task, 'exec_energy', 0) + getattr(task, 'upload_energy', 0)\
                                + getattr(task, 'download_energy', 0)

            total_delay += max(0.0, wf.finish_time - wf.deadline)

        if verbose:
            print(f"[T={self.time:.3f}] Total Energy Consumed = {total_energy:.3f} J")
            print(f"total_delay: {total_delay:.3f}")

        reward = - (self.qoe_energy_weight * total_energy + self.qoe_delay_weight * total_delay)
        return reward, total_energy, total_delay

    def get_makespan(self):
        return max((vm.task_end_time for vm in self.vm_pool if vm.task_end_time is not None), default=0)

    _compute_total_energy = compute_episode_reward

DWFSCEnv = FogCloudWorkflowEnv

