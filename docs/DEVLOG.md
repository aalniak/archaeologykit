# ArchaeologyKit Development Journal

A running log of development progress, decisions, and learnings.

---

## Session 1: Environment Setup & Verification
**Date**: 2026-01-22

### Objective
Migrate ArchaeologyKit project to a fresh environment and verify everything works correctly.

### Actions Taken

#### 1. Project Analysis
Analyzed the existing project structure:
```
archaeologykit/
├── archaeologykit/          # Core Python library
│   ├── __init__.py          # Exports: Model, Profiler, Decomposer, Matcher, Validator
│   ├── model.py             # Multi-framework model wrapper (PyTorch, TensorFlow, JAX, NumPy)
│   ├── profiler/            # Stage 1: Behavioral probing
│   │   ├── probes.py        # 5 probes: Linearity, FrequencyResponse, Invariance, Temporal, Sensitivity
│   │   ├── profiler.py      # Orchestrator for running probes
│   │   └── signature.py     # BehavioralSignature dataclass
│   ├── decomposer.py        # Stage 2: Structural analysis
│   ├── matcher.py           # Stage 3: Pattern matching (11+ algorithm patterns)
│   └── validator.py         # Stage 4: Validation tests
├── examples/
│   └── simple_demo.py       # Full pipeline demo
├── tests/
│   └── test_archaeologykit.py  # 9 tests covering all stages
├── pyproject.toml           # Package configuration
└── SETUP_UBUNTU.md          # Setup instructions
```

#### 2. Virtual Environment Setup
Created isolated Python environment:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Updated `SETUP_UBUNTU.md` to standardize on `.venv` directory naming.

#### 3. Bug Fixes
Ran tests and discovered 3 failures. Fixed 2 bugs:

**Bug 1: `is_linear` property not working** (`signature.py`)
- **Problem**: The property was looking for `probe_type == "linearity"` but `LinearityProbe` uses `probe_type = "mathematical"`
- **Solution**: Changed to first look by probe name, then fall back to checking all mathematical probes

**Bug 2: numpy boolean comparison** (`test_archaeologykit.py`)
- **Problem**: Tests used `assert signature.is_linear is True` but numpy returns `np.True_` which is not identical to Python's `True`
- **Solution**: Changed to equality comparison `== True`

#### 4. Verification
- **Tests**: All 9 tests pass ✅
- **Demo**: Full pipeline runs successfully, correctly identifying a moving average filter as linear with memory

#### 5. Workflow Created
Created `.agent/workflows/dev.md` for quick reference on development commands.

### Current State
- ✅ Environment: `.venv` created and working
- ✅ Tests: 9/9 passing
- ✅ Demo: Working end-to-end
- ✅ Documentation: Updated

---

## Session 2: Interactive Dashboard
**Date**: 2026-01-22

### Objective
Build a Streamlit-based interactive dashboard for visualizing ArchaeologyKit results.

### Actions Taken

#### 1. Dependencies Installed
```bash
pip install streamlit plotly
```

#### 2. Dashboard Structure Created
```
dashboard/
├── app.py                    # Main entrypoint with branding
├── pages/
│   ├── 1_📊_Profiler.py      # Behavioral profiling stage
│   ├── 2_🔧_Decomposer.py    # Structural analysis stage
│   ├── 3_🎯_Matcher.py       # Hypothesis matching stage
│   └── 4_✅_Validator.py     # Validation stage
├── components/
│   ├── model_input.py        # Model selection (5 demo models)
│   ├── probe_charts.py       # Plotly visualizations
│   └── hypothesis_cards.py   # Styled match cards
└── utils/
    ├── session.py            # Session state management
    └── styles.py             # Custom dark theme CSS
```

#### 3. Features Implemented
- **Dark theme** with gradient backgrounds and modern aesthetics
- **Profiler page**: Model selection, probe execution, tabbed results with:
  - Linearity gauge chart
  - Frequency response (Bode plot)
  - Sensitivity heatmap
  - Temporal fingerprint
  - Invariance bar chart
- **Decomposer page**: Component graph display
- **Matcher page**: Pattern library browser, ranked hypothesis cards
- **Validator page**: Confidence display, test results list

#### 4. Demo Models Included
- Moving Average (Lowpass filter)
- Linear Transform
- ReLU Network (nonlinear)
- Highpass Filter
- Identity

### Running the Dashboard
```bash
cd /media/SSD/vins-rev/archaeologykit
source .venv/bin/activate
streamlit run dashboard/app.py
```

Opens at `http://localhost:8501`

### Current State
- ✅ Dashboard starts successfully
- ✅ Dark theme with gradients working
- ✅ 4 stage pages created
- ✅ Plotly visualizations implemented
