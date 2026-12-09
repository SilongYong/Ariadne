# Ariadne: Trajectory Planning without Trajectory Data

Official repository for **Trajectory Planning without Trajectory Data: A
Manifold-Guided Approach**.

Silong Yong, Anji Liu, Cunxi Dai, Carl Busart, Guanya Shi, Yilun Du, Katia
Sycara, and Yaqi Xie.

[[Paper](https://arxiv.org/abs/2610.08863)] [[Blog post](https://silongyong.github.io/blog/ariadne.html)]

![Ariadne method overview](teaser.png)

## Code

This release contains the flow models, data loaders, and planning code for **Maze**, **DualKUKA**, and **YAM**. Datasets, checkpoints, and YAM scene resources are available in the download below.

### Setup and commands

Install dependencies, then run the scripts directly; no package installation or `PYTHONPATH` configuration is needed. Python 3.10 was used for training/planning and YAM scene checks. For the original Maze D4RL simulator, see the tested legacy environment in [Maze evaluation](experiments/maze/README.md).

```bash
pip install -r requirements.txt
python experiments/maze/train.py --help
python experiments/maze/evaluate.py --help
python experiments/yam/train.py --help
python experiments/yam/plan.py --help
python experiments/yam/evaluate.py --help
python experiments/dualkuka/train.py --help
python experiments/dualkuka/evaluate.py --help
```

See [experiment commands](docs/experiments.md) for full training and evaluation examples.

### Training and evaluation data

Download [**ariadne-data.tar.gz**](https://drive.google.com/file/d/1vgYAR6J09qGVUYoWsx3HNNBJS8QqFUcV/view?usp=sharing): one archive containing all 19 data/checkpoint files plus YAM scene resources. Run the following from the **code repository root** (the directory containing `README.md`, `experiments/`, and `common/`). The downloaded archive can stay in your Downloads folder:

```bash
cd /path/to/Ariadne
tar -xzf ~/Downloads/ariadne-data.tar.gz
```

Replace `/path/to/Ariadne` with your cloned repository directory and `~/Downloads/ariadne-data.tar.gz` with the actual download path. Extraction creates `data/` and `checkpoints/` directly alongside `experiments/`:

```text
Ariadne/
├── README.md
├── experiments/
├── common/
├── data/
│   ├── README.md
│   ├── SHA256SUMS
│   ├── file_manifest.json
│   ├── maze/
│   ├── dualkuka/
│   └── yam/
│       └── scene/       # Alongside the YAM .npy files
└── checkpoints/
    ├── maze/
    ├── dualkuka/
    └── yam/
```

Do not extract into an extra `data/` or `ariadne-data/` subdirectory. If you already extracted elsewhere, move the resulting `data/` and `checkpoints/` directories into the repository root. Run the experiment commands from that same root directory.

| Directory | Contents |
|---|---|
| `data/maze/` | Medium and large training HDF5 files |
| `data/dualkuka/` | Three training datasets and three matching pairs of Euler EE / joint evaluation files |
| `data/yam/` | Training states, evaluation pairs, and reconstructed scene resources |
| `checkpoints/maze/`, `checkpoints/dualkuka/`, `checkpoints/yam/` | Six pretrained flow checkpoints |


### Layout

```text
experiments/
  maze/           train.py, evaluate.py, plan.py
  dualkuka/       train.py, evaluate.py
  yam/            train.py, plan.py, evaluate.py
common/           Shared models, datasets, planning functions and robot assets
configs/          Recorded DualKUKA configurations
scripts/          Configuration-based evaluation launcher
```

## Citation

If you find this work useful, please cite:

```bibtex
@article{yong2026trajectory,
  title={Trajectory Planning without Trajectory Data: A Manifold-Guided Approach},
  author={Yong, Silong and Liu, Anji and Dai, Cunxi and Busart, Carl and Shi, Guanya and Du, Yilun and Sycara, Katia and Xie, Yaqi},
  journal={arXiv preprint arXiv:2610.08863},
  year={2026}
}
```

The same entry is available in [`CITATION.bib`](CITATION.bib).
