# HSNN — Homeostatic Self-organizing Neural Network

A computational neuroscience project demonstrating that **biologically-inspired physical constraints cause functional specialization to emerge spontaneously**, without explicit design, and that the resulting structure confers measurable performance advantages on complex multi-task problems.

---

## Core Claims

| Claim | Evidence | Experiment |
|-------|----------|-----------|
| Spatial cost causes functional localization | Removing cost: \|corr\| drops 0.972 → 0.070 | v13 |
| Localized structure carries real function | Removing specialist neurons: ΔfitA=−5.2, ΔfitB=+1.2 (task-specific dissociation) | v27 |
| HSNN v1.0 outperforms PPO on complex tasks | 7T: v29−PPO=+3.69, t=2.71, p<0.05 (first statistically significant win) | v31 |
| Dynamic reallocation is the causal mechanism | Removing reallocation: 10T v29(3.98) > NoRealloc(1.31), t=2.20, p<0.05 | v32 |
| FakeHSNN capacity limit at N/K≈40 | Silence rate jumps 0.01→0.40 when N/K drops below 40 | v32 |

---

## Architecture: HSNN v1.0 (v29)

HSNN v1.0 is a fixed-budget spiking neural network with **allocation-only evolution**:

```
Budget B = a_fire + a_maintain + a_connect  (fixed, cannot be inflated)
Allocation vector (a_fire, a_maintain, a_connect) evolved by 1+1 ES
```

Key design principles:
- **No external reward signal** — all learning is driven by internal homeostatic error (PE×ΔE)
- **Compression bias** — spatial proximity reduces maintenance cost → localization emerges as energy efficiency
- **Dual timescale** — fast Hebbian plasticity + slow homeostatic adjustment
- **Goodhart-proof** — fixing the denominator prevents metric gaming

Brain-like allocation reproduces at 6–7/8 seeds across all budget levels (a_maintain > a_fire).

---

## Three-Stage Causal Proof ("壊して証明")

```
v13: Remove spatial cost   → functional localization disappears  (|corr|: 0.972 → 0.070)
v27: Remove specialist neurons → specific task function disappears  (ΔfitA=−5.2, ΔfitB=+1.2)
v32: Remove reallocation   → multi-task advantage disappears  (10T: p<0.05)
```

Each stage *breaks* one mechanism and measures the causal consequence.

---

## Scaling Results (v31)

Dynamic reallocation explains why HSNN wins on complex tasks:

| Task count | si_v29 | si_Fake | mtr_v29 | v29 vs PPO |
|-----------|--------|---------|---------|------------|
| 2T | 0.86 | 0.99 | 0.06 | +2.45 |
| 3T | 0.92 | 0.99 | 0.05 | +1.81 |
| 5T | **1.16** | **0.61** | **0.24** | ≈0 (boundary) |
| 7T | 1.28 | 0.70 | 0.23 | **+3.69 (p<0.05)** |
| 10T | 1.17 | 0.61 | 0.17 | +2.55 |

At 5+ tasks: FakeHSNN hits its capacity limit (si_Fake: 0.99→0.61); v29 adapts by sharing neurons across tasks (mtr: 5%→24%). 5T is the crossover boundary — whether v29 wins or ties depends on random seed; 7T is the primary evidence (t=2.71, p<0.05).

---

## Capacity Law (v32)

For FakeHSNN (static partition), silence rate is determined by N/K:

| N/K | sil_Fake |
|-----|---------|
| 100 | 0.01 |
| 50  | 0.01 |
| 40  | **0.40** ← capacity limit |
| 20  | 0.40–0.54 |
| 10  | 0.52 |

**N/K ≈ 40 (40 neurons per task) is the FakeHSNN capacity limit.**
v29 mtr increases as N/K decreases — defensive multitasking under scarcity.

Unexpected finding: NoRealloc (dynamic exclusive assignment) < FakeHSNN (static fixed assignment) at 10T, because unstable task assignment destroys previously learned representations each generation.

---

## Repository Structure

```
HSNN/
├── multitask_env.py          # Base 2-task environment (TaskAGrid, TaskBGrid, MultiTaskEnv)
├── README.md
├── docs/                     # Figures and initial reports
└── experiments/
    ├── v2_energy_balance/
    ├── v3_hierarchical_prediction/
    ├── v4_crisis_inheritance/
    ├── v5_info_stdp/
    ├── v7_surprise_economy/
    ├── v9_catastrophic_forgetting/
    ├── v10_physics_forgetting/
    ├── v11_conduction_delay/
    ├── v12_multitask_integration/
    ├── v13_localization_causal/    # Spatial cost → localization (causal proof 1)
    ├── v14_no_tau/
    ├── v15_inheritance_function/
    ├── v16_longterm_transfer/
    ├── v17_causal_verification/
    ├── v18_stress_test/
    ├── v19_prefrontal/
    ├── v20_parallel_tasks/
    ├── v21_attention_economy/
    ├── v22_inhibitory_neurons/
    ├── v23_firing_cost/
    ├── v24_physical_firing/
    ├── v25_attention_comparison/
    ├── v26_benchmark/
    ├── v27_lesion/                 # Specialist neuron → function (causal proof 2)
    ├── v28_ablation/
    ├── v29_fixed_budget/           # HSNN v1.0 design (fixed budget + allocation ES)
    ├── v30_validation/             # Performance benchmark (PPO/FakeHSNN comparison)
    ├── v31_scaling/                # Scaling law + dynamic reallocation measurement
    └── v32_mechanism/              # Reallocation causal proof + N/K capacity law
```

Each experiment directory contains:
- `experiment_vXX.py` — runnable experiment script
- `report_vXX.md` — results and theoretical interpretation
- `results_vXX.png` — figures

---

## Environment

### Base environment (`multitask_env.py`)

Used in experiments v2–v29. Contains two task classes and a switching wrapper:

| Class | Task | Reward structure |
|-------|------|-----------------|
| `TaskAGrid` | Mine avoidance | Immediate penalty on contact |
| `TaskBGrid` | Predator evasion | Async — reward delayed until escape |
| `MultiTaskEnv` | 50/50 random switching between A and B | No task ID given to agent |

### Extended environment (defined inside `experiment_v31_scaling.py` and `experiment_v32_mechanism.py`)

Used in v31/v32 for scaling to 7T and 10T. `MultiTaskSeqEnv` with 10 tasks:

| Index | Class | Variant |
|-------|-------|---------|
| 0 | Task1Grid | Mine avoidance (5×5) |
| 1 | Task2Grid | Predator evasion (T_move=3) |
| 2 | Task3Grid | Continuous food collection |
| 3 | Task4Grid | Maze navigation |
| 4 | Task5Grid | Multi-mine (3 mines) |
| 5 | Task1bGrid | Large grid mine avoidance (7×7) |
| 6 | Task2bGrid | Fast predator (T_move=2) |
| 7 | Task3bGrid | Fast food reset (fi=5) |
| 8 | Task4bGrid | Large maze (6×6) |
| 9 | Task5bGrid | Fewer mines (2 mines) |

---

## Paper Position

This work is intended for submission to Emergent Ventures / ML for Neuroscience venues.

Final claim:
> "HSNN v1.0's multi-task advantage is caused by dynamic reallocation — neurons sharing across tasks (mtr: 5%→24% at 5T+). Removing reallocation collapses 10-task performance (p<0.05). FakeHSNN's capacity limit is quantified at N/K≈40. The intermediate condition (unstable exclusive assignment) is worse than both full sharing and static partition, revealing a stability-flexibility tradeoff."
