import math
from .workflow_env_erl import FogCloudWorkflowEnv as OriginalEnvironment
from src.resources.workflow_instance import Workflow

LAST_EPISODE = None

ENERGY_REFERENCE_J = 55.62696769501417
TIME_REFERENCE_S = 3.494833511442

def reference_values(workflow, local_frequency, estimator):
    return ENERGY_REFERENCE_J, TIME_REFERENCE_S

def weighted_cost(energy, tardiness, energy_reference, time_reference, alpha):
    if not (0 <= alpha <= 1 and energy_reference > 0 and time_reference > 0
            and all(math.isfinite(x) for x in (energy,tardiness,energy_reference,time_reference,alpha))
            and energy >= 0 and tardiness >= 0):
        raise ValueError('Invalid objective inputs')
    return alpha * energy / energy_reference + (1-alpha) * tardiness / time_reference

class PhysicalWorkflowEnvironment(OriginalEnvironment):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.physical_alpha = float(self.qoe_energy_weight)
        if not 0 <= self.physical_alpha <= 1 or not math.isclose(self.qoe_delay_weight,1-self.physical_alpha):
            raise ValueError('Physical objective requires alpha and 1-alpha')
        locals_ = [v for v in self.vm_pool if v.vm_type == 'local']
        if len(locals_) != 1:
            raise ValueError('This experiment uses one local device')
        self.physical_references = {}
        for w in self.workflow_set:
            wf = Workflow(w['id'],w['dag'],w['task_sizes'],w['upload_sizes'],w['download_sizes'],
                          w['arrival_time'],w['total_size'],w['deadline_factor'],w.get('task_computations'))
            if wf.workflow_id in self.physical_references:
                raise ValueError('Duplicate workflow identifier')
            self.physical_references[wf.workflow_id] = reference_values(wf,locals_[0].capacity,self.energy_estimator)

    def compute_episode_reward(self, verbose=False):
        global LAST_EPISODE
        if self.future_workflows or len(self.running_workflows)!=len(self.physical_references) or not all(w.is_finished() for w in self.running_workflows):
            raise RuntimeError('Physical episode fitness requires all workflows to finish')
        rows = []
        for w in self.running_workflows:
            energy = sum(t.exec_energy+t.upload_energy+t.download_energy for t in w.task_dict.values())
            tardiness = max(0.,w.finish_time-w.deadline)
            er,tr = self.physical_references[w.workflow_id]
            cost = weighted_cost(energy,tardiness,er,tr,self.physical_alpha)
            rows.append(dict(workflow_id=w.workflow_id,energy_J=float(energy),tardiness_s=float(tardiness),
                             energy_reference_J=er,time_reference_s=tr,relative_energy=float(energy/er),
                             relative_tardiness=float(tardiness/tr),weighted_cost=float(cost)))
        cost=sum(r['weighted_cost'] for r in rows);energy=sum(r['energy_J'] for r in rows);tardiness=sum(r['tardiness_s'] for r in rows)
        self.last_physical_episode = dict(alpha=self.physical_alpha,workflows=len(rows),energy_J=energy,tardiness_s=tardiness,
             relative_energy_sum=sum(r['relative_energy'] for r in rows),relative_tardiness_sum=sum(r['relative_tardiness'] for r in rows),
             weighted_cost_sum=cost,rows=rows)
        LAST_EPISODE=self.last_physical_episode
        return -cost,energy,tardiness

    _compute_total_energy = compute_episode_reward

def install():

    import src.envs.workflow_env_erl as module
    if module.FogCloudWorkflowEnv not in (OriginalEnvironment,PhysicalWorkflowEnvironment):
        raise RuntimeError('Unexpected environment replacement')
    module.FogCloudWorkflowEnv=PhysicalWorkflowEnvironment
    module.DWFSCEnv=PhysicalWorkflowEnvironment
