# Can It Play DOOM? — Zero-Shot ViZDoom RL Agent

> Built during **Yugaantar 2026 · DevForge (Track 1: "Can It Play DOOM?")** — a 20-hour hackathon sprint on 3 local MacBooks (no cloud, no Colab).

A custom recurrent reinforcement learning agent trained from scratch with PPO to play **unseen DOOM levels zero-shot**: navigating multi-room layouts, surviving ambushes, collecting keycards, unlocking doors, and reaching exits using ego-centric spatial sensors.

---

## Hackathon Context & Origin

This project was built in a **20-hour, 3-member team sprint** on top of the official DevForge `doom_env` ViZDoom Gymnasium starter wrapper (`env/`, `maps/`, `validate.py`, `tests/`).

- **Original team hackathon repository:** [`Atharv1507/CAN-IT-PLAY-DOOM`](https://github.com/Atharv1507/CAN-IT-PLAY-DOOM)
- **Team plan & task split:** See [`PLAN.md`](PLAN.md) and [`docs/DOOM_Project_Brief_v3.pdf`](docs/DOOM_Project_Brief_v3.pdf)
- **Why this repo has a single consolidated commit:** During the hackathon, code and checkpoints were pushed into one team member's repository; this mirror preserves a clean standalone copy on my profile (`PartishThero`) with the final `model.pt` weights intact via Git LFS.
- **My role (Person 3 — Model & Submission):** Designed and implemented [`submission/model.py`](submission/model.py) (`RayEncoder`, `EntityEncoder`, `VitalsEncoder`, `GRU` + episodic memory, privileged critic, and 5 discrete action heads), [`submission/agent.py`](submission/agent.py) (checkpoint loading, memory resets, `<40 ms` CPU inference), hosted Training Run B (`training/configs/runB*.json`), and handled `validate.py` & Git LFS weights packaging.

---

## Agent Architecture (`submission/model.py`)

Rather than encoding slow raw `rgb`/`depth` frames on laptop hardware, `DoomNet` consumes structured ego-centric observations (`rays`, `visible_entities`, `vitals`):

- **`RayEncoder`:** Circular-padded 1D CNN (`Conv1d` + `GELU` + `LayerNorm`) over 64 ego-centric rays (`distance` + 6-class one-hot `hit_type`).
- **`EntityEncoder`:** Masked attention pooling over up to 32 visible entities using learned entity-type embeddings and velocity-compressed spatial features.
- **`VitalsEncoder`:** Normalized MLP over 17 player vitals (health, armor, weapon/ammo, 6 keycards/skulls, and velocity).
- **Short-Term & Episodic Memory:** A `GRU` (`hidden_size=256`) paired with a 64-slot episodic memory bank (`mem_dim=128`) so the agent can remember locked doors after finding a keycard.
- **Multi-Head Actor + Privileged Critic:** 5 discrete action heads (`move`, `turn`, `attack`, `use`, `weapon`) mapped to ViZDoom's 9-button `MultiBinary` space, trained with an asymmetric privileged critic head.
- **Fast CPU Inference:** Evaluated at `~0.95–1.34 ms` mean (`~2.3–3.1 ms` p99) per decision on 1 CPU thread (`training/results.csv`), well under the 40 ms evaluation budget.

---

## Training Pipeline (`training/`)

- **Custom PPO (`training/ppo.py`, `training/train.py`):** Built without off-the-shelf RL libraries, using shaped rewards aligned with the competition scorer (`training/rewards.py`).
- **Procedural Map Curriculum (`training/maps/udmf_gen.py`):** Multi-stage curriculum across generated UDMF WADs (`training/maps/wads/`), progressing from navigation and combat to keycard-locked multi-room stages (`runA*.json`, `runB*.json`).
- **Trained Weights:** Stored at `submission/weights/model.pt` via Git LFS (`4.2 MB`).
- **Evaluation Logs:** Checkpoint progression across held-out stages is tracked in [`training/results.csv`](training/results.csv).

---

## Quickstart & Validation

Set up the environment using Python 3.13 and [uv](https://docs.astral.sh/uv/):

```bash
git lfs pull            # ensure submission/weights/model.pt is fetched
uv sync                 # installs vizdoom, gymnasium, and env/ in editable mode
uv run python validate.py
```

Or validate inside the official Docker evaluation container:

```bash
docker build -t devforge-doom .
python validate.py --docker --image devforge-doom
```

Run the test suite:

```bash
uv run pytest
```

---

## Repository Layout

```text
CAN-IT-PLAY-DOOM/
├── submission/
│   ├── model.py              # DoomNet (RayEncoder, EntityEncoder, VitalsEncoder, GRU + episodic memory)
│   ├── agent.py              # DoomAgent evaluation entrypoint
│   └── weights/model.pt      # Final trained checkpoint (Git LFS)
├── training/
│   ├── ppo.py, train.py      # Custom PPO training loop
│   ├── rewards.py, envs.py   # Shaped rewards & vectorized training env
│   ├── configs/              # Run A & Run B curriculum configs
│   ├── maps/                 # UDMF generator + generated/held-out WADs
│   ├── evaluate.py           # Held-out checkpoint evaluator
│   └── results.csv           # Evaluation metrics across training checkpoints
├── env/                      # Official DevForge ViZDoom Gymnasium wrapper (doom_env)
├── docs/                     # Brief PDF, CONTRACT.md, RULES.md, EVALUATION.md, SUBMISSION.md
├── PLAN.md                   # 20-hour, 3-MacBook team execution plan
└── validate.py               # Official submission validator
```
