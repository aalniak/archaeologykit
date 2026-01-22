# ArchaeologyKit Setup on Ubuntu 22.04 (AGX Orin)

## Quick Start

```bash
# 1. Navigate to project
cd /media/SSD/vins-rev/archaeologykit

# 2. Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -e .

# 4. Run demo
python examples/simple_demo.py
```

## For Development

```bash
# Activate venv first
source .venv/bin/activate

# Install with dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v
```

## Optional: PyTorch for Jetson (AGX Orin)

```bash
# See: https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/
pip install --no-cache https://developer.download.nvidia.com/compute/redist/jp/v60/pytorch/torch-2.3.0+nv24.05.14719450-cp310-cp310-linux_aarch64.whl
```

## With Dashboard (when implemented)

```bash
pip install -e ".[dashboard]"
streamlit run dashboard/app.py
```
