# Installation

Use a separate environment. The recorded study runtime was Linux with Python 3.10.4 and an NVIDIA RTX 4090. Metadata permits Python 3.10–3.12 for lightweight preprocessing/evaluation; this does not establish training equivalence across these Python versions.

## CUDA 12.1 training

Run the following from the source repository:

```bash
conda create -n scovot python=3.10.4 pip
conda activate scovot
python -m pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-pyg-cu121.txt
python -m pip install -e ".[train]"
python scripts/build_ot.py
python -m scovot --help
```

Install an appropriate NVIDIA driver and make sure `nvidia-smi` sees the selected device. The PyTorch command follows the official [PyTorch 2.5.0 installation instructions](https://pytorch.org/get-started/previous-versions/). A matching driver is required; a separate system CUDA toolkit is not needed to use the supplied PyTorch/PyG binary wheels.

The extension requirements use the official [PyG PyTorch 2.5.0/CUDA 12.1 wheel index](https://data.pyg.org/whl/torch-2.5.0+cu121.html). PyG uses the `torch-2.5.0` index for the PyTorch 2.5 series, as described in its [installation documentation](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html). These requirements use binary wheels only; they do not silently compile extensions against a different toolchain.

## CPU training

```bash
conda create -n scovot-cpu python=3.10.4 pip
conda activate scovot-cpu
python -m pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-pyg-cpu.txt
python -m pip install -e ".[train]"
python scripts/build_ot.py
```

Use `--device cpu` for training. CPU and CUDA wheels must not be mixed. The [CPU extension index](https://data.pyg.org/whl/torch-2.5.0+cpu.html) supplies the matching PyG binaries. CPU runs support the workflow but are not the recorded GPU benchmark environment.

## Native transport backend

`python scripts/build_ot.py` builds `src/scovot/transport/libot.so` from the included C++ source. The build requires Linux and a C++11 compiler, normally `g++`. Set `CXX` or pass `--compiler` to select another installed compiler. The command prints its compiler version and build flags. The native backend is built locally and is not included as a precompiled binary.

The source checkout and editable install make the locally built library available to the package. Building a Python wheel alone does not build this library. On Windows, use a Linux environment such as WSL for training with the native backend.

## Lightweight tools and tests

```bash
python -m pip install -e ".[dev]"
python -m scovot --help
python -m pytest tests/test_cli.py tests/test_data.py tests/test_evaluation.py
```

These commands need the scientific Python base dependencies but do not require PyTorch, PyG, or the native transport library. `train --help` also uses only the command parser. Actual training additionally requires the training extra and matching PyG extensions.

`environment.yml` records a separate Python 3.10.4 environment and the non-hardware-specific training dependencies. If you use it, complete the PyTorch, PyG extension, editable-package, and native-library steps above. It is not a lockfile for the full historical environment.

## Dependency versions

| Component | Recorded training version |
| --- | --- |
| Python | 3.10.4 |
| PyTorch | 2.5.0+cu121 |
| torch-geometric | 2.5.3 |
| torch-sparse | 0.6.18+pt25cu121 |
| pyg-lib | 0.4.0+pt25cu121 |
| NumPy | 1.26.4 |
| SciPy | 1.15.3 |
| scikit-learn | 1.7.2 |
| POT | 0.9.5 |
| Scanpy | 1.9.8 |
| AnnData | 0.9.1 |

The installation files additionally select a matching `torch-scatter` wheel. Packages without a recorded exact version use bounded constraints rather than an invented historical pin. `scanpy` remains a training dependency because the archived training implementation imports it.
