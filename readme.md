<h1 align="center">Immortal</h1>

**A GPU-Accelerated Riichi Mahjong Simulator for Fast Reinforcement Learning in PyTorch.**

## Quick Start

**Requirements**: NVIDIA GPU with CUDA toolkit (`nvcc` / NVRTC), Python >= 3.10, PyTorch with CUDA.

```bash
git clone https://github.com/my4f175/immortal
cd immortal
pip install -e .
```

Verify the CUDA runtime and simulator invariants:

```bash
pytest tests/test_cuda_runtime.py tests/test_sim_benchmark.py
```

## Basic Usage

### Vectorized GPU Simulation

```python
import torch
from immortal.env.immortal_env import ImmortalEnv

# Simulate 4,096 half-games (hanchan) in parallel on GPU
env = ImmortalEnv(num_envs=4096, round_mode="half", device="cuda")
env.reset(base_seed=42)

actions = torch.empty(env.num_envs, dtype=torch.int32, device="cuda")
while not env.done.all():
    # env.legal_action_mask: [B, 85] uint8, env.current_player: [B] int8
    env.sample_random_legal(actions)
    env.step(actions)

# Final scores [B, 4] (sum = 100,000) and ranks [B, 4] in {0, 1, 2, 3}
print(env.scores[:4], env.ranks[:4])
```

### CRN 4-Seat Evaluation (1v3)

```python
from immortal.eval.evaluator import ImmortalEvaluator, RandomLegalAgent

evaluator = ImmortalEvaluator(batch_size=1024, round_mode="half", device="cuda")
report = evaluator.evaluate_1v3(
    candidate=RandomLegalAgent(),
    baseline=RandomLegalAgent(),
    num_seeds=256,        # 256 seeds x 4 seats = 1,024 duplicate games
    seed_base=200001,
)
print(report.summary())
```

Custom agents only need to implement `act_subset(env, env_ids=None) -> torch.Tensor` (int32 actions in `[0, 85)`) and optional `reset_state(slot_ids=None)`. Native GPU wrappers are available in `immortal.models` (`ImmortalV2Agent`, `PrismV2Agent`, `MiaiAgent`).

## Acknowledgement

- [Mahjax](https://github.com/nissymori/mahjax): Inspiration for GPU-vectorized Riichi Mahjong simulation.
- [Epsilon](https://github.com/KoutaChan/Epsilon): Reference Prism baseline model & Transformer observation and tokenization design.
- [Mikiri](https://github.com/nanomena/mikiri): Open-source Miai inference engine & 4-player Riichi feature and action specification.