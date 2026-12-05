import math
import numpy as np
from collections import deque

class VMInstance:
    __slots__ = [
        'vm_id', 'vm_type', 'capacity', 'start_time', 'distance', 'sigma2',
        'is_rented', 'task_count', 'uploading_queue', 'task_queue',
        'task_running', 'task_end_time', 'last_task_end_time', 'end_time',
        'penalty', 'env', 'bandwidth', 'path_loss_exp'
    ]

    def __init__(self, vm_id, vm_type, capacity, start_time, distance, sigma2, env=None, bandwidth=64, path_loss_exp=4):
        self.vm_id = vm_id
        self.vm_type = vm_type
        self.capacity = capacity
        self.start_time = start_time
        self.distance = distance
        self.sigma2 = sigma2
        self.is_rented = False
        self.task_count = 0
        self.uploading_queue = deque()
        self.task_queue = deque()
        self.task_running = None
        self.task_end_time = None
        self.last_task_end_time = None
        self.end_time = None
        self.penalty = 0
        self.env = env
        self.bandwidth = bandwidth
        self.path_loss_exp = path_loss_exp

    def assign_task(self, task, current_time):
        if any(task is t for t, _ in self.task_queue) or self.task_running is task:
            return
        self.task_queue.append((task, current_time))
        self.task_count += 1

        task.assigned_vm = self.vm_id

    def update(self, current_time):
        EPS = 1e-3

        if self.task_running:
            if abs(current_time - self.task_end_time) <= EPS:
                self.task_running.mark_finished(self.task_end_time)
                self.task_running = None

        if self.task_running is None and self.task_queue:
            task, assign_time = self.task_queue.popleft()
            exec_time = task.execution_time_on(self.capacity)
            actual_end_time = round(current_time + exec_time, 3)

            self.task_running = task
            self.task_end_time = actual_end_time
            self.last_task_end_time = actual_end_time
            self.end_time = math.ceil(actual_end_time / 3600) * 3600

            task.mark_executing(current_time, self.vm_id)
            if self.start_time is None:
                self.start_time = current_time
                self.is_rented = True

            if self.env:
                self.env.register_task_end_event(actual_end_time, task)

    def get_penalty(self):
        return self.penalty

    def is_task_deadline_ok(self, task, current_time):

        estimated_execution_time = task.execution_time_on(self.capacity)
        return (self.get_estimated_ready_time(current_time) + estimated_execution_time) <= task.deadline

    def get_state_vector(self, task, current_time, fittest_vms, vm_costs):
        task_deadline_ok = self.is_task_deadline_ok(task, current_time)
        incurred_cost = vm_costs.get(self, self.calculate_incurred_cost(task, current_time))
        remaining_time = self.remaining_time(task, current_time)
        is_fittest = self in fittest_vms

        return [
            1.0 if task_deadline_ok else 0.0,
            incurred_cost,
            remaining_time,
            1.0 if is_fittest else 0.0
        ]

    def get_estimated_ready_time(self, current_time):

        ready_time = current_time
        if self.task_running:

            ready_time = max(ready_time, self.task_end_time)

        for task in self.uploading_queue:

            upload_duration = task.upload_size / self.bandwidth
            exec_time = task.execution_time_on(self.capacity)

            ready_time += upload_duration

        for task, assign_time in self.task_queue:
            exec_time = task.execution_time_on(self.capacity)
            ready_time += exec_time

        return ready_time

