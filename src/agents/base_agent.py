from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import torch

class BaseAgent(ABC):

    def __init__(self, agent_id: str, device: str = 'cpu'):

        self.agent_id = agent_id
        self.device = device
        self.policy = None

    @abstractmethod
    def act(self, state: Any, **kwargs) -> Any:

        pass

    @abstractmethod
    def reset(self):

        pass

    def to(self, device: str):

        self.device = device
        if self.policy is not None:
            self.policy = self.policy.to(device)

    def eval(self):

        if self.policy is not None:
            self.policy.eval()

    def train(self):

        if self.policy is not None:
            self.policy.train()

    def save(self, path: str):

        if self.policy is not None:
            torch.save(self.policy.state_dict(), path)

    def load(self, path: str):

        if self.policy is not None:
            self.policy.load_state_dict(torch.load(path, map_location=self.device))

    def __repr__(self):
        return f"{self.__class__.__name__}(id={self.agent_id}, device={self.device})"

class ESAgentBase(BaseAgent):

    def __init__(self, agent_id: str, device: str = 'cpu'):
        super().__init__(agent_id, device)
        self.fitness = None
        self.makespan = None
        self.noise = {}

    @abstractmethod
    def clone(self) -> 'ESAgentBase':

        pass

    @abstractmethod
    def mutate(self, noise_std: float = 0.025):

        pass

    def set_fitness(self, fitness: float):

        self.fitness = fitness

    def set_makespan(self, makespan: float):

        self.makespan = makespan

    def get_fitness(self) -> Optional[float]:

        return self.fitness

    def get_performance_metrics(self) -> Dict[str, float]:

        return {
            'fitness': self.fitness,
            'makespan': self.makespan
        }

    def get_noise_params(self) -> Dict[str, Any]:

        return self.noise.copy()

    def clear_noise(self):

        self.noise = {}

    def reset(self):

        super().reset()
        self.fitness = None
        self.makespan = None
        self.noise = {}
        if self.policy is not None:
            self.policy.eval()
