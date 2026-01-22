---
description: Development workflow for ArchaeologyKit
---

# ArchaeologyKit Development

## Setup Environment (first time)

1. Navigate to project:
```bash
cd /media/SSD/vins-rev/archaeologykit
```

// turbo
2. Create virtual environment:
```bash
python3 -m venv .venv
```

// turbo
3. Activate virtual environment:
```bash
source .venv/bin/activate
```

// turbo
4. Install with dev dependencies:
```bash
pip install -e ".[dev]"
```

## Daily Development

// turbo
1. Activate virtual environment:
```bash
cd /media/SSD/vins-rev/archaeologykit
source .venv/bin/activate
```

// turbo
2. Run tests:
```bash
pytest tests/ -v
```

// turbo
3. Run demo:
```bash
cd examples && python simple_demo.py
```

## Project Structure
- `archaeologykit/` - Core library (Model, Profiler, Decomposer, Matcher, Validator)
- `tests/` - Test suite
- `examples/` - Demo scripts
- `docs/plans/` - Design documents

## Next Steps (TODO)
- [ ] Build interactive dashboard (streamlit)
- [ ] Create case studies (KalmanNet, Sorting Network, Neural PID)
- [ ] Extend pattern library
