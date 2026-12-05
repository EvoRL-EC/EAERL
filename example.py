from pathlib import Path

import torch

from configs.parameters import policy
from src.agents.es_agent import ESAgent
from src.envs import objective
from src.envs.evaluator import Evaluator
from src.utils.create_vm_pool import build_fog_cloud_vm_types
from src.workflow_gen.energy_aware_wf_gen import generate_mixed_real_workflows


def main():
    torch.set_num_threads(1)
    agent = ESAgent(policy_config=policy, device="cpu")
    weights = torch.load(Path("models") / "EAERL.pth", map_location="cpu", weights_only=True)
    agent.policy.load_state_dict(weights, strict=True)
    agent.set_training_mode(False)

    workflows = generate_mixed_real_workflows(
        n=30, poisson_lambda=0.15, deadline_factor=1.0, scale="small", seed=1228
    )
    resources = build_fog_cloud_vm_types(num_local=1, num_edge=5, num_cloud=1)
    objective.install()
    simulator = Evaluator({
        "workflow_set": workflows, "vm_types": resources, "event_driven": True,
        "seed": 1228, "qoe_energy_weight": 0.5, "qoe_delay_weight": 0.5,
    })
    simulator.evaluate(agent)
    result = objective.LAST_EPISODE
    print(f"Energy (J): {result['energy_J']:.6f}")
    print(f"Tardiness (s): {result['tardiness_s']:.6f}")
    print(f"Normalized QoE cost: {result['weighted_cost_sum']:.6f}")


if __name__ == "__main__":
    main()
