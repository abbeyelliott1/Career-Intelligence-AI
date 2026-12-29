## Development Environment

The current model evaluation benchmarks were validated using
Python 3.12.7 on macOS.

### Installation

Create an isolated Python environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install the tested dependencies and project package:

```bash
python -m pip install -r requirements-tested.txt
python -m pip install -e . --no-deps
```

### Runtime Configuration

The following settings are recommended when running
transformer-based evaluations on the tested macOS environment:

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
```

### Testing

```bash
python -m unittest discover -s tests -v
```

### Model Evaluation

```bash
python -m career_intelligence.evaluation.evaluate_recommendations
python -m career_intelligence.evaluation.evaluate_skill_normalization
```

The dependency versions reflect the current working development
environment. Installation in a fresh environment and cross-platform
compatibility have not yet been independently validated.