# EAERL

EAERL schedules ready workflow tasks on local, edge and cloud resources. This repository contains the attention policy, evolutionary optimizer and event-driven scheduling simulator used in the paper.

Default NES settings in `configs/parameters.py` use an initial noise standard deviation of 0.025, a learning rate of 0.01 and a noise decay of 0.999.

## Run a main-experiment instance

From the repository root, use Python 3.10 and run the following commands. The example runs on CPU.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python example.py
```

The example loads `models/EAERL.pth` and schedules 30 workflows from one Small/S2 test instance. Expected output, rounded to six decimals:

```text
Energy (J): 982.042011
Tardiness (s): 0.000000
Normalized QoE cost: 8.827032
```

## Repository contents

- `src/` contains the EAERL implementation and simulator. `configs/` contains policy and simulation settings.
- `data/` contains the Montage, CyberShake, Inspiral and SIPHT workflow templates in Pegasus DAX format.
