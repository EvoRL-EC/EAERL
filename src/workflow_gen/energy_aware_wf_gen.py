import random
import numpy as np
import xml.etree.ElementTree as ET

def parse_real_workflow_xml(xml_path):

    namespace = {'dax': 'http://pegasus.isi.edu/schema/DAX'}

    tree = ET.parse(xml_path)
    root = tree.getroot()

    dag = {}

    for job in root.findall(".//dax:job", namespace):
        task_id = job.attrib["id"]
        dag[task_id] = []

    for child in root.findall(".//dax:child", namespace):
        child_id = child.attrib["ref"]

        for parent in child.findall("dax:parent", namespace):
            parent_id = parent.attrib["ref"]
            if parent_id in dag:
                dag[parent_id].append(child_id)

    return dag

def _generate_real_workflow_instance(wf_id, dag, deadline_factor=5):

    renamed_dag = {
        f"{wf_id}-{tid}": [f"{wf_id}-{succ}" for succ in successors]
        for tid, successors in dag.items()
    }

    task_sizes = {}
    task_computations = {}
    upload_sizes = {}
    download_sizes = {}

    for tid in renamed_dag:

        task_type_rand = random.random()
        if task_type_rand < 0.5:
            task_size_mb = random.uniform(10, 50) / 10
            computation_gcycles = random.uniform(1.0, 5.0) / 10
        elif task_type_rand < 0.8:
            task_size_mb = random.uniform(50, 200) / 10
            computation_gcycles = random.uniform(5.0, 25.0) / 10
        else:
            task_size_mb = random.uniform(200, 500) / 10
            computation_gcycles = random.uniform(50, 250) / 10

        task_size_bits = task_size_mb * 1024 * 1024 * 8

        upload_ratio = random.uniform(0.6, 0.7)
        upload_size_bits = task_size_bits* upload_ratio
        download_size_bits = task_size_bits* (1 - upload_ratio)

        computation_cycles = computation_gcycles * 1e9

        task_sizes[tid] = round(task_size_bits, 0)
        task_computations[tid] = round(computation_cycles, 0)
        upload_sizes[tid] = round(upload_size_bits, 0)
        download_sizes[tid] = round(download_size_bits, 0)

    total_work = sum(task_sizes.values())
    total_computation = sum(task_computations.values())
    total_upload = sum(upload_sizes.values())
    total_download = sum(download_sizes.values())

    return {
        'id': wf_id,
        'dag': renamed_dag,
        'task_sizes': task_sizes,
        'task_computations': task_computations,
        'upload_sizes': upload_sizes,
        'download_sizes': download_sizes,
        'total_size': round(total_work, 2),
        'total_computation': round(total_computation, 2),
        'deadline_factor': deadline_factor
    }

_WORKFLOW_TEMPLATES = {}

def _get_workflow_template(wf_type, scale='small'):

    cache_key = f"{wf_type}_{scale}"
    if cache_key not in _WORKFLOW_TEMPLATES:
        if wf_type == 'M':
            if scale == 'small':
                _WORKFLOW_TEMPLATES[cache_key] = parse_real_workflow_xml("data/Montage_25.xml")
            elif scale == 'medium':
                _WORKFLOW_TEMPLATES[cache_key] = parse_real_workflow_xml("data/Montage_50.xml")
            elif scale == 'large':
                _WORKFLOW_TEMPLATES[cache_key] = parse_real_workflow_xml("data/Montage_100.xml")
            else:
                _WORKFLOW_TEMPLATES[cache_key] = parse_real_workflow_xml("data/Montage_25.xml")
        elif wf_type == 'C':
            if scale == 'small':
                _WORKFLOW_TEMPLATES[cache_key] = parse_real_workflow_xml("data/CyberShake_30.xml")
            elif scale == 'medium':
                _WORKFLOW_TEMPLATES[cache_key] = parse_real_workflow_xml("data/CyberShake_50.xml")
            elif scale == 'large':
                _WORKFLOW_TEMPLATES[cache_key] = parse_real_workflow_xml("data/CyberShake_100.xml")
            else:
                _WORKFLOW_TEMPLATES[cache_key] = parse_real_workflow_xml("data/CyberShake_30.xml")
        elif wf_type == 'E':
            if scale == 'small':
                _WORKFLOW_TEMPLATES[cache_key] = parse_real_workflow_xml("data/Sipht_30.xml")
            elif scale == 'medium':
                _WORKFLOW_TEMPLATES[cache_key] = parse_real_workflow_xml("data/Sipht_60.xml")
            elif scale == 'large':
                _WORKFLOW_TEMPLATES[cache_key] = parse_real_workflow_xml("data/Sipht_100.xml")
            else:
                _WORKFLOW_TEMPLATES[cache_key] = parse_real_workflow_xml("data/Sipht_30.xml")
        elif wf_type == 'L':
            if scale == 'small':
                _WORKFLOW_TEMPLATES[cache_key] = parse_real_workflow_xml("data/Inspiral_30.xml")
            elif scale == 'medium':
                _WORKFLOW_TEMPLATES[cache_key] = parse_real_workflow_xml("data/Inspiral_50.xml")
            elif scale == 'large':
                _WORKFLOW_TEMPLATES[cache_key] = parse_real_workflow_xml("data/Inspiral_100.xml")
            else:
                _WORKFLOW_TEMPLATES[cache_key] = parse_real_workflow_xml("data/Inspiral_30.xml")
    return _WORKFLOW_TEMPLATES[cache_key]

def generate_mixed_real_workflows(n=20, poisson_lambda=0.05, seed=None, deadline_factor=5, ddl_range=None, scale='small'):

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    if ddl_range is None:

        workflow_ddl_factors = [deadline_factor] * n
    else:

        workflow_ddl_factors = random.choices(ddl_range, k=n)

    if scale == 'medium':

        scale_distribution = {'small': 0.1, 'medium': 0.9}
    elif scale == 'large':

        scale_distribution = {'small': 0.1, 'medium': 0.2, 'large': 0.7}
    else:

        scale_distribution = {'small': 1.0}

    workflow_scales = []
    for s, ratio in scale_distribution.items():
        count = int(n * ratio)
        workflow_scales.extend([s] * count)

    while len(workflow_scales) < n:
        workflow_scales.append(scale)

    random.shuffle(workflow_scales)

    selected_types = random.choices(list(REAL_WORKFLOW_TYPES.keys()), k=n)
    inter_arrivals = np.random.exponential(scale=1 / poisson_lambda, size=n)
    arrival_times = np.round(np.cumsum(inter_arrivals), 4)

    workflow_set = []

    for idx, (t, wf_type, ddl_factor, wf_scale) in enumerate(zip(arrival_times, selected_types, workflow_ddl_factors, workflow_scales)):
        wf_id = f"{wf_type}{idx + 1}"

        dag = _get_workflow_template(wf_type, wf_scale)

        wf = _generate_real_workflow_instance(wf_id, dag, ddl_factor)
        wf['arrival_time'] = t
        wf['deadline_factor'] = ddl_factor
        wf['scale'] = wf_scale

        workflow_set.append(wf)

    return workflow_set

REAL_WORKFLOW_TYPES = {
    'M': 'M',
    'C': 'C',
    'E': 'E',
    'L': 'L',
}
