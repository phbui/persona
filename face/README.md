# Face module

This is the code of the paper. Set-up, run steps and results are in the [main README](../README.md).

- `app.py` starts the training wizard. Run it from this folder, because the code reads `data/` and `models/` relative to the current folder.
- `ai/` holds the state encoder, the reward model and the Proximal Policy Optimization (PPO) policy.
- `ui/` holds the screens for human feedback, automated training and generation.
- `data/` holds the character, the 30 situations, the reward curves and the drawings of the three models.
- `models/` appears on the first run. It receives the trained policies and the adapters of the reward model.
- `data_analysis.py` summarises a survey export placed in `data/responses/`.
