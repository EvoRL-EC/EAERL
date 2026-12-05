from enum import Enum, auto

class TaskStatus(Enum):

    INACTIVE = auto()
    READY = auto()
    UPLOADING = auto()
    EXECUTING = auto()
    DOWNLOADING = auto()
    FINISHED = auto()

class VMStatus(Enum):

    IDLE = auto()
    BUSY = auto()
    TERMINATED = auto()

class WorkflowStatus(Enum):

    PENDING = auto()
    RUNNING = auto()
    FINISHED = auto()
    FAILED = auto()
