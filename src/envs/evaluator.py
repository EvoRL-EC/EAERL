import torch
import numpy as np
from typing import Dict, Any, Optional
import time

class Evaluator:

    def __init__(self, env_config: Dict[str, Any]):
        self.env_config = env_config

        self.eval_stats = {
            'total_evaluations': 0,
            'total_time': 0.0,
            'avg_time_per_eval': 0.0,
        }

        self._agent_type_cache = {}
        self._is_herl_agent_cache = {}

        self._agent_device_cache = {}

    def _get_agent_type(self, agent):

        agent_id = id(agent)
        if agent_id in self._agent_type_cache:
            return self._agent_type_cache[agent_id]

        if hasattr(agent, 'get_action'):
            agent_type = 'ppo'
        elif hasattr(agent, 'policy') and hasattr(agent, 'act'):

            is_herl = (hasattr(agent.policy, 'use_hierarchy') and
                        getattr(agent.policy, 'use_hierarchy', False))
            agent_type = 'herl' if is_herl else 'es'
        elif hasattr(agent, 'name') and agent.name in ['GPHH', 'Genetic-Programming-Agent']:

            agent_type = 'es'
        elif hasattr(agent, 'act') and hasattr(agent, 'name'):

            agent_type = 'rule_based'
        elif hasattr(agent, 'act'):

            agent_type = 'es'
        else:
            agent_type = 'rule_based'

        self._agent_type_cache[agent_id] = agent_type
        return agent_type

    def _get_agent_device(self, agent):

        agent_id = id(agent)
        if agent_id in self._agent_device_cache:
            return self._agent_device_cache[agent_id]

        try:
            if hasattr(agent, 'policy') and agent.policy is not None:

                device = next(agent.policy.parameters()).device
            elif hasattr(agent, 'device'):

                device = torch.device(agent.device)
            else:

                device = torch.device('cpu')
        except Exception:

            device = torch.device('cpu')

        self._agent_device_cache[agent_id] = device
        return device

    def evaluate(self, agent, flag: bool = True, verbose: bool = False, detailed_stats: bool = False, collect_resource_stats: bool = False):

        start_time = time.time()
        self.eval_stats['total_evaluations'] += 1

        from .workflow_env_erl import FogCloudWorkflowEnv, filter_env_config

        env_config = filter_env_config(self.env_config)

        env = FogCloudWorkflowEnv(**env_config)

        result = self._evaluate_standard(env, agent, flag, verbose, detailed_stats, collect_resource_stats)

        eval_time = time.time() - start_time
        self.eval_stats['total_time'] += eval_time
        self.eval_stats['avg_time_per_eval'] = (
            self.eval_stats['total_time'] / self.eval_stats['total_evaluations']
        )

        return result

    def _evaluate_standard(self, env, agent, flag: bool, verbose: bool, detailed_stats: bool = False, collect_resource_stats: bool = False):

        reward = 0
        step = 0

        _collect_res = detailed_stats or collect_resource_stats
        resource_stats = {
            'vm_type_selections': [],
            'vm_capacities_selected': [],
            'vm_capacities_available_min': [],
            'vm_capacities_available_max': [],
        } if _collect_res else None

        consecutive_no_progress = 0
        max_no_progress = 100

        while True:
            ready_tasks = env.task_queue
            if not ready_tasks:
                prev_time = env.time
                env.advance_time()

                if env.time == prev_time and not env.event_manager.has_event():
                    consecutive_no_progress += 1
                    if consecutive_no_progress >= max_no_progress:

                        if not env.future_workflows and all(wf.is_finished() for wf in env.running_workflows):

                            break
                        else:

                            raise RuntimeError(
                                f"Deadlock detected: no progress for {max_no_progress} iterations. "
                                f"Time: {env.time}, Future workflows: {len(env.future_workflows)}, "
                                f"Running workflows: {len(env.running_workflows)}, "
                                f"Finished workflows: {sum(1 for wf in env.running_workflows if wf.is_finished())}"
                            )
                else:
                    consecutive_no_progress = 0
            else:
                consecutive_no_progress = 0
                task = env.task_queue[0]
                if flag:

                    task_info, vm_info = env._get_state()
                    if task_info is None or vm_info is None:

                        env.advance_time()
                        continue

                    actual_device = self._get_agent_device(agent)
                    task_info_tensor = torch.tensor(task_info, dtype=torch.float32, device=actual_device)
                    vm_info_tensor = torch.tensor(vm_info, dtype=torch.float32, device=actual_device)

                    state_dict = {
                        'task_features': task_info_tensor,
                        'vm_features': vm_info_tensor
                    }

                    agent_type = self._get_agent_type(agent)

                    if agent_type == 'ppo':

                        if hasattr(agent, 'network_type') and agent.network_type == 'rule_selector_ppo':

                            result = agent.get_action(state_dict, return_full_info=True, env=env, task=task)
                        else:

                            result = agent.get_action(state_dict, return_full_info=True)

                        if isinstance(result, tuple):
                            idx, log_prob, value = result
                        else:
                            idx = result
                        config = None
                    elif agent_type == 'erl':

                        idx = agent.act(task_info_tensor, vm_info_tensor)
                        config = None
                    elif agent_type == 'rule_based':

                        selected_vm = agent.act(task, env)

                        try:
                            idx = env.vm_pool.index(selected_vm)
                        except (ValueError, AttributeError):
                            idx = 0
                        config = None
                    else:

                        idx = agent.act(task_info_tensor, vm_info_tensor)
                        config = None

                    candidate_vms = env.vm_pool
                    if idx < len(candidate_vms):
                        selected_vm = candidate_vms[idx]
                    else:

                        selected_vm = candidate_vms[0]
                        config = None
                else:

                    selected_vm = agent.act(task, env)
                    config = None

                env.step(task, selected_vm)

                if _collect_res and resource_stats is not None:
                    vm_type = selected_vm.vm_type
                    resource_stats['vm_type_selections'].append(vm_type)
                    resource_stats['vm_capacities_selected'].append(selected_vm.capacity)
                    cap_list = [vm.capacity for vm in env.vm_pool]
                    resource_stats['vm_capacities_available_min'].append(min(cap_list))
                    resource_stats['vm_capacities_available_max'].append(max(cap_list))

            if not env.future_workflows and all(wf.is_finished() for wf in env.running_workflows):

                finish_times = [max(t.end_time for t in wf.task_dict.values()) for wf in env.running_workflows]
                for wf, finish_time in zip(env.running_workflows, finish_times):
                    wf.finish_time = finish_time

                reward, total_energy, total_delay = env.compute_episode_reward(False)

                if detailed_stats:
                    result = self._collect_detailed_stats(env, reward, total_energy, total_delay, resource_stats, verbose)
                    return result
                elif collect_resource_stats:
                    result = self._collect_resource_stats_only(env, reward, total_energy, total_delay, resource_stats)
                    return result
                else:
                    if verbose:
                        print(f"[Evaluation] Total Energy: {total_energy:.2f} J, Total Delay: {total_delay:.2f} s, Reward: {reward:.2f}")
                    return reward

            step += 1

        return reward if not (detailed_stats or collect_resource_stats) else {'reward': reward, 'error': 'Evaluation did not complete properly'}

    def _collect_detailed_stats(self, env, reward, total_energy, total_delay, resource_stats, verbose=False):

        workflow_delay_ratios = []
        workflow_details = []

        for wf in env.running_workflows:
            wf_delay = max(0.0, wf.finish_time - wf.deadline) if wf.finish_time is not None else 0
            deadline_allowance = wf.deadline - wf.arrival_time
            delay_ratio = wf_delay / deadline_allowance if deadline_allowance > 0 else 0.0

            late_tasks = sum(1 for task in wf.task_dict.values()
                           if hasattr(task, 'end_time') and task.end_time > task.deadline)
            total_tasks_in_wf = len(wf.task_dict)

            workflow_delay_ratios.append(delay_ratio)

            slack_time = max(0.0, wf.deadline - wf.finish_time) if wf.finish_time is not None else 0
            slack_rate = slack_time / deadline_allowance if deadline_allowance > 0 else 0.0

            task_execution_history = []
            for task_id, task in wf.task_dict.items():
                if hasattr(task, 'start_time') and hasattr(task, 'end_time') and task.start_time is not None and task.end_time is not None:
                    task_execution_history.append({
                        'task_id': task_id,
                        'start_time': task.start_time,
                        'end_time': task.end_time,
                        'deadline': task.deadline,
                        'assigned_vm': getattr(task, 'assigned_vm', None),
                        'upload_time': getattr(task, 'upload_time', 0),
                        'exec_time': getattr(task, 'exec_time', 0),
                        'download_time': getattr(task, 'download_time', 0),
                        'ready_time': getattr(task, 'ready_time', None),
                        'predecessors': task.predecessors if hasattr(task, 'predecessors') else [],
                        'successors': task.successors if hasattr(task, 'successors') else []
                    })

            workflow_details.append({
                'workflow_id': wf.workflow_id,
                'deadline': wf.deadline,
                'arrival_time': wf.arrival_time,
                'finish_time': wf.finish_time,
                'delay': wf_delay,
                'delay_ratio': delay_ratio,
                'deadline_allowance': deadline_allowance,
                'slack_time': slack_time,
                'slack_rate': slack_rate,
                'total_tasks': total_tasks_in_wf,
                'late_tasks': late_tasks,
                'late_task_rate': late_tasks / total_tasks_in_wf if total_tasks_in_wf > 0 else 0,
                'task_execution_history': task_execution_history
            })

        avg_delay_ratio = sum(workflow_delay_ratios) / len(workflow_delay_ratios) if workflow_delay_ratios else 0.0
        total_late_tasks = sum(wf['late_tasks'] for wf in workflow_details)
        total_tasks_all = sum(wf['total_tasks'] for wf in workflow_details)
        overall_late_task_rate = total_late_tasks / total_tasks_all if total_tasks_all > 0 else 0.0

        raw_data = {
            'vm_type_selections': resource_stats['vm_type_selections']
        }
        if resource_stats.get('vm_capacities_selected'):
            raw_data['vm_capacities_selected'] = resource_stats['vm_capacities_selected']
            raw_data['vm_capacities_available_min'] = resource_stats['vm_capacities_available_min']
            raw_data['vm_capacities_available_max'] = resource_stats['vm_capacities_available_max']
        resource_stats_summary = {
            'raw_data': raw_data,
            'total_selections': len(resource_stats['vm_type_selections']),
            'workflow_details': workflow_details
        }

        detailed_result = {
            'reward': reward,
            'total_energy': total_energy,
            'total_delay': total_delay,
            'total_tasks': sum(len(wf.task_dict) for wf in env.running_workflows),
            'total_workflows': len(env.running_workflows),
            'makespan': env.get_makespan(),
            'late_tasks': total_late_tasks,
            'late_task_rate': overall_late_task_rate,
            'avg_delay_ratio': avg_delay_ratio,
            'workflow_delay_ratios': workflow_delay_ratios,
            'workflow_details': workflow_details,
            'resource_selection_stats': resource_stats_summary,
            'vm_utilization': [
                {'vm_type': vm.vm_type, 'capacity': vm.capacity, 'task_count': vm.task_count}
                for vm in env.vm_pool
            ],
            'dependency_locality': self._compute_dependency_locality(env),
        }

        if verbose:
            print(f"[Evaluation] Total Energy: {total_energy:.2f} J, Total Delay: {total_delay:.2f} s, Reward: {reward:.2f}")
            print(f"[Evaluation] Total Tasks: {detailed_result['total_tasks']}, Workflows: {detailed_result['total_workflows']}")
            print(f"[Evaluation] Late Tasks: {sum(wf['late_tasks'] for wf in detailed_result['workflow_details'])}")

        return detailed_result

    def _collect_resource_stats_only(self, env, reward, total_energy, total_delay, resource_stats):

        vm_type_selections = resource_stats.get('vm_type_selections', [])
        vm_capacities_selected = resource_stats.get('vm_capacities_selected', [])
        vm_capacities_min = resource_stats.get('vm_capacities_available_min', [])
        vm_capacities_max = resource_stats.get('vm_capacities_available_max', [])

        raw_data = {'vm_type_selections': vm_type_selections}
        if vm_capacities_selected:
            raw_data['vm_capacities_selected'] = vm_capacities_selected
            raw_data['vm_capacities_available_min'] = vm_capacities_min
            raw_data['vm_capacities_available_max'] = vm_capacities_max

        resource_stats_summary = {
            'raw_data': raw_data,
            'total_selections': len(vm_type_selections),
        }

        vm_utilization = [
            {'vm_type': vm.vm_type, 'capacity': vm.capacity, 'task_count': vm.task_count}
            for vm in env.vm_pool
        ]

        dependency_locality = self._compute_dependency_locality(env)

        return {
            'reward': reward,
            'total_energy': total_energy,
            'total_delay': total_delay,
            'makespan': env.get_makespan(),
            'total_tasks': sum(len(wf.task_dict) for wf in env.running_workflows),
            'total_workflows': len(env.running_workflows),
            'resource_selection_stats': resource_stats_summary,
            'vm_utilization': vm_utilization,
            'dependency_locality': dependency_locality,
        }

    def _compute_dependency_locality(self, env):

        vm_id_to_type = {vm.vm_id: vm.vm_type for vm in env.vm_pool}
        total_same_tier_edges = 0
        total_dep_edges = 0
        for wf in env.running_workflows:
            for task_id, task in wf.task_dict.items():
                task_vm_type = vm_id_to_type.get(getattr(task, 'assigned_vm', None))
                for pred_id in task.predecessors:
                    if pred_id in wf.task_dict:
                        pred_task = wf.task_dict[pred_id]
                        pred_vm_type = vm_id_to_type.get(getattr(pred_task, 'assigned_vm', None))
                        total_dep_edges += 1
                        if task_vm_type is not None and pred_vm_type is not None and task_vm_type == pred_vm_type:
                            total_same_tier_edges += 1
        return {
            'same_tier_edges': total_same_tier_edges,
            'total_dep_edges': total_dep_edges,
        }

    def get_performance_stats(self) -> Dict[str, Any]:

        return self.eval_stats.copy()

    def clear_stats(self):

        self.eval_stats = {
            'total_evaluations': 0,
            'total_time': 0.0,
            'avg_time_per_eval': 0.0,
        }
