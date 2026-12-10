# PIML-RHC: Physics-Informed Transformer Control for Eco-Driving

PIML-RHC investigates whether a transformer policy trained through a differentiable
vehicle model can produce receding-horizon powertrain actions for heavy-duty
eco-driving. The policy predicts torque, gear and braking actions from recent
vehicle state and a preview of the road and reference speed.

**Paper:** Arnon Bruno Ventrilho Dos Santos, Marco Antonio Zanata Alves and
Luiz Eduardo Soares de Oliveira, “PIML-RHC as a Control Method: A
Physics-Informed Transformer Policy for Real-Time Eco-Driving,” *2026 American
Control Conference*, pp. 4429–4434. [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11616493/).

## Method

```mermaid
flowchart LR
    A[Recent state and road preview] --> B[Transformer policy]
    B --> C[Torque, gear and brake]
    C --> D[Differentiable vehicle model]
    D --> E[Speed, energy and drivability losses]
    E -. training gradients .-> B
    C --> F[Receding-horizon control loop]
```

The repository contains the policy, differentiable simulation and controller
implementations, as well as a trained checkpoint and its normalization data.
See [`project/models.py`](project/models.py), [`project/utils.py`](project/utils.py),
and [`project/controllers/`](project/controllers/).

## Published evaluation and artifact limits

The paper reports evaluation on **50 tracks of 60 steps** and a **72.7 ms median
end-to-end loop time** on a Raspberry Pi 4B hardware-in-the-loop setup. These
figures are reported by the paper; they have not been reproduced from this
checkout. The paper's abstract does not supply uncertainty intervals for these
figures. Consult the [paper](https://ieeexplore.ieee.org/abstract/document/11616493/)
for the experiment design, comparisons and limitations.

This checkout is not yet a complete reproduction artifact:

- [`project/evaluate_rhc.py`](project/evaluate_rhc.py) imports `analysis.py`,
  which is not included here. The full benchmark and statistical analysis
  therefore cannot currently run from a fresh checkout.
- The Raspberry Pi hardware setup and recorded paper results are not included.
  The relationship between this checkpoint and the exact published experiment
  snapshot has not yet been established.
- The stored configuration targets CUDA and a substantial training run. Training
  writes checkpoints and normalization statistics into `project/`; use a copy
  of the checkout to preserve the supplied artifacts.
- A fixed-depth neural network does not by itself provide a hard real-time or
  closed-loop safety guarantee.

## Verify the model on a CPU

The following smoke test loads the supplied checkpoint and runs one synthetic
forward pass. It is a software check, not a reproduction of the paper's results.
It was tested with Python 3.10 and the pinned CPU PyTorch version below.

```bash
git clone https://github.com/arnonbruno/piml_rhc.git
cd piml_rhc
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-smoke.txt
python -m unittest discover -s tests -v
```

The full training and evaluation environments are not yet pinned or verified.
Training is started from the `project` directory with `python main.py`, after
installing its dependencies and reviewing `config/config.json`; the default
configuration is computationally expensive and writes output files. The
evaluation script additionally requires the missing `analysis.py` module.

## Citation

Citation metadata is provided in [`CITATION.cff`](CITATION.cff). The paper's
bibliographic record is also available from [DBLP](https://dblp.org/rec/conf/amcc/SantosAO26).

## License

A license has not yet been established for this repository. Please contact the
authors before reusing the code, checkpoint or other materials.
