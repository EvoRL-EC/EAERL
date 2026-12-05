from .task_instance import Task
from .enums import TaskStatus
from collections import deque
import json
import os

def _load_simulation_params():

    config_path = os.path.join(os.path.dirname(__file__), '..', '..', 'configs', 'simulation_params.json')
    try:
        with open(config_path, 'r') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {
            'workflow': {'average_speed': 5e9, 'slack_factor': 5}
        }

_SIM_PARAMS = _load_simulation_params()

class Workflow:
    def __init__(self, workflow_id, dag_structure, task_sizes, upload_sizes, download_sizes, arrival_time, total_size, deadline_factor, task_computations=None):

        self.workflow_id = workflow_id
        self.dag = dag_structure

        self.task_dict = {}
        for tid in dag_structure:
            computation_cycles = task_computations.get(tid) if task_computations else None
            self.task_dict[tid] = Task(
                task_id=tid,
                size=task_sizes[tid],
                upload=upload_sizes[tid],
                download=download_sizes[tid],
                successors=self.dag.get(tid, []),
                computation_cycles=computation_cycles
            )
        self.arrival_time = arrival_time
        self.finish_time = None
        self.deadline = None
        self.total_size = total_size
        self.deadline_factor = deadline_factor
        self.slack_factor = _SIM_PARAMS.get('workflow', {}).get('slack_factor', 5)

        self.total_tasks = len(self.task_dict)
        self.finished_count = 0

        self.predecessors = {tid: [] for tid in dag_structure}

        self.completed_task_ids = set()
        self.pending_check_tasks = set()
        self.ready_task_ids = set()
        self.task_order = {tid: idx for idx, tid in enumerate(self.task_dict)}
        for tid, succs in dag_structure.items():
            for s in succs:
                self.predecessors[s].append(tid)
        for tid in self.task_dict:
            self.task_dict[tid].predecessors = self.predecessors.get(tid, [])

            if len(self.task_dict[tid].predecessors) == 0:
                self.pending_check_tasks.add(tid)

        self._assign_task_deadlines()

    def _assign_task_deadlines(self):

        ave_speed = _SIM_PARAMS.get('workflow', {}).get('average_speed', 5e9)

        for task in self.task_dict.values():
            if hasattr(task, 'computation_cycles') and task.computation_cycles is not None:

                task.exec_time_on_fastest = task.computation_cycles / ave_speed
            else:

                task.exec_time_on_fastest = task.size / ave_speed

        latest_finish = {tid: 0.0 for tid in self.task_dict}

        from collections import deque
        in_degree = {tid: 0 for tid in self.task_dict}
        for parent, children in self.dag.items():
            for child in children:
                in_degree[child] += 1
        queue = deque([tid for tid, deg in in_degree.items() if deg == 0])
        est = {tid: 0.0 for tid in self.task_dict}

        while queue:
            current = queue.popleft()
            current_finish = est[current] + self.task_dict[current].exec_time_on_fastest
            for succ in self.dag.get(current, []):
                est[succ] = max(est[succ], current_finish)
                in_degree[succ] -= 1
                if in_degree[succ] == 0:
                    queue.append(succ)

        latest_finish = {tid: float('inf') for tid in self.task_dict}
        out_degree = {tid: len(self.dag.get(tid, [])) for tid in self.task_dict}
        queue = deque([tid for tid, deg in out_degree.items() if deg == 0])

        for tid in queue:
            latest_finish[tid] = est[tid] + self.task_dict[tid].exec_time_on_fastest

        while queue:
            current = queue.popleft()
            current_lft = latest_finish[current]
            for parent in self.predecessors[current]:
                parent_exec = self.task_dict[parent].exec_time_on_fastest
                proposed_lft = current_lft - parent_exec
                if proposed_lft < latest_finish[parent]:
                    latest_finish[parent] = proposed_lft
                    queue.append(parent)

        for tid, task in self.task_dict.items():
            scaled_lft = latest_finish[tid] * self.deadline_factor * self.slack_factor
            task.deadline = self.arrival_time + scaled_lft

        self.deadline = max(task.deadline for task in self.task_dict.values())

    def topological_sort_kahn(self):
        from collections import deque
        in_degree = {tid: 0 for tid in self.task_dict}
        for tid, succs in self.dag.items():
            for s in succs:
                in_degree[s] += 1

        queue = deque([tid for tid, deg in in_degree.items() if deg == 0])
        sorted_list = []

        while queue:
            current = queue.popleft()
            sorted_list.append(self.task_dict[current])
            for succ in self.dag.get(current, []):
                in_degree[succ] -= 1
                if in_degree[succ] == 0:
                    queue.append(succ)

    def get_ready_tasks(self):
        ready_tasks = []
        stale_ids = []
        for task_id in sorted(self.ready_task_ids, key=self.task_order.get):
            task = self.task_dict.get(task_id)
            if task is None:
                stale_ids.append(task_id)
            elif task.status == TaskStatus.READY and not task.scheduled:
                ready_tasks.append(task)
            elif task.status != TaskStatus.READY or task.scheduled:
                stale_ids.append(task_id)

        for task_id in stale_ids:
            self.ready_task_ids.discard(task_id)
        return ready_tasks

    def get_completion_ratio(self):
        return self.finished_count / self.total_tasks if self.total_tasks > 0 else 0.0

    def is_finished(self):
        return self.finished_count == self.total_tasks

    def update_task_readiness(self, current_time=None):

        completed = {t.task_id for t in self.task_dict.values() if t.status == TaskStatus.FINISHED}
        for t in self.task_dict.values():
            if t.status == TaskStatus.INACTIVE and t.is_ready(completed):
                t.mark_ready(current_time=current_time if current_time is not None else 0)
                self.ready_task_ids.add(t.task_id)

    def mark_task_scheduled(self, task_id):

        self.ready_task_ids.discard(task_id)

    def mark_task_completed(self, task_id):

        self.completed_task_ids.add(task_id)
        self.finished_count += 1

        for succ_id in self.dag.get(task_id, []):
            if succ_id not in self.completed_task_ids:
                self.pending_check_tasks.add(succ_id)

    def update_task_readiness_incremental(self, current_time=None):

        ready_tasks = []
        to_remove = set()

        for task_id in self.pending_check_tasks:
            task = self.task_dict.get(task_id)
            if task is None:
                to_remove.add(task_id)
                continue

            if task.status == TaskStatus.INACTIVE and all(
                pred_id in self.completed_task_ids for pred_id in task.predecessors
            ):
                task.mark_ready(current_time=current_time if current_time is not None else 0)
                self.ready_task_ids.add(task_id)
                if not task.scheduled:
                    ready_tasks.append(task)
                to_remove.add(task_id)

        self.pending_check_tasks -= to_remove
        return ready_tasks
