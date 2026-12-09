# Draft validation

Validation used Python 3.10, PyTorch 2.4.1+cu121 and NumPy 2.2.6, with CPU execution. These are the observed smoke-test versions, not a fully locked or exhaustively tested environment.

- All Python sources parsed. Direct script entry points require no package installation.
- Extracted Maze, YAM and DualKUKA planning kernels produced exactly equal waypoint tensors to their original source functions for fixed weights, inputs and random seed. This is a limited regression check, not a comparison over all evaluation problems.
- All three training entry points completed one epoch. Maze used the existing medium HDF5 with one 100,000-state batch; YAM and DualKUKA used small synthetic arrays to exercise loading, optimization and checkpoint output.
- Maze and YAM each generated one path using an existing checkpoint and real data. Endpoint errors were reported; collision success was not inferred.
- DualKUKA nv7 completed one real evaluation problem with its recorded checkpoint, sequential IK and waypoint collision checks.
- Bundled DualKUKA assets loaded in PyBullet; forward/inverse kinematics passed a round-trip smoke check.
- Four unit tests cover normalization (including a constant joint), problem ordering, straight reference curves, and planner step bounds.

Run the small data-independent checks with:

```bash
python tests/test_core.py
```

After renaming the bundled artifacts, the direct YAM planning script and the configuration-based DualKUKA evaluation launcher each completed one real problem using the renamed data and checkpoints. Archive members were checked against the original file hashes; all six checkpoints loaded strictly into their stated architectures.

Full retraining, full evaluation sweeps, GPU validation and paper-table reproduction have not been performed for this draft.

## Updated evaluation checks

- Maze evaluation completed one native D4RL medium episode (600 steps) and one large episode (800 steps), using actual environment rewards and the environment's normalized-score function. These are execution checks, not a 100-episode benchmark.
- Maze training completed one epoch after removal of the composition branch.
- The reconstructed YAM scene checked all 3,551 training states and all 130 evaluation pairs. The configured obstacle intersects 3 training states; the raw self-contact count includes closed-finger contacts and is not used for validity by default.
- YAM offscreen EGL rendering passed outside the sandbox; a scene image was inspected.
