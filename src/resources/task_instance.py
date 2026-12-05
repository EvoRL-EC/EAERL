from .enums import TaskStatus

class Task:
    __slots__ = [
        'task_id', 'size', 'upload_size', 'download_size', 'computation_cycles',
        'successors', 'predecessors', 'status', 'start_time', 'end_time',
        'ready_time', 'assigned_vm', 'scheduled', 'deadline', 'penalty',
        'exec_energy', 'upload_energy', 'download_energy',
        'upload_time', 'download_time', 'exec_time', 'total_energy', 'delay',
        'exec_time_on_fastest'
    ]

    def __init__(self, task_id, size, upload_size=None, download_size=None,
                 successors=None, computation_cycles=None,
                 upload=None, download=None):

        if upload is not None and upload_size is None:
            upload_size = upload
        if download is not None and download_size is None:
            download_size = download

        self.task_id = task_id
        self.size = size
        self.upload_size = upload_size
        self.download_size = download_size
        self.computation_cycles = computation_cycles
        self.successors = successors or []
        self.predecessors = []

        self.status = TaskStatus.INACTIVE
        self.start_time = None
        self.end_time = None
        self.ready_time = None
        self.assigned_vm = None
        self.scheduled = False
        self.deadline = None
        self.penalty = 0
        self.exec_energy = 0
        self.upload_energy = 0
        self.download_energy = 0
        self.upload_time = 0
        self.download_time = 0
        self.exec_time = 0
        self.total_energy = 0
        self.delay = 0

    def is_ready(self, completed_tasks):

        return self.status == TaskStatus.INACTIVE and all(
            pred in completed_tasks for pred in self.predecessors
        )

    def mark_ready(self, current_time):
        self.status = TaskStatus.READY
        self.ready_time = current_time

    def mark_executing(self, current_time, vm_id):
        self.status = TaskStatus.EXECUTING
        self.start_time = current_time
        self.assigned_vm = vm_id

    def mark_finished(self, current_time):
        self.status = TaskStatus.FINISHED
        self.end_time = current_time

    def execution_time_on(self, vm_capacity):

        return self.computation_cycles / vm_capacity

    def is_finished(self):
        return self.status == TaskStatus.FINISHED

    def is_ready_to_schedule(self):
        return self.status == TaskStatus.READY

    def get_delay(self, current_time=None):

        if current_time is None:
            current_time = self.end_time

        if current_time > self.deadline:
            self.delay = current_time - self.deadline
            return self.delay
        return self.delay
