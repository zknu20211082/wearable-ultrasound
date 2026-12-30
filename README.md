# Personal ultrasound templates for repeated reaching

This repository evaluates how much tissue displacement can be estimated from movement phase, a short ultrasound reference and concurrent electromyography and accelerometry. It also evaluates walking echo decorrelation and transfer of tibialis anterior fascicle estimates between two tasks. Outcomes retain their original units. The analysis is retrospective.

## Quick start

The tested environment used Linux, Bash, CPython 3.13.5, PyTorch 2.7.1 with CUDA 12.8 and one NVIDIA RTX 4090. The analysis scripts use relative paths. Install a compatible build of PyTorch and the pinned packages in an isolated environment. The first test uses synthetic arrays and needs no recordings or GPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
bash run.sh test
```

The figures require a licensed local installation of Arial, including the bold face. Check availability with `fc-match Arial` and `fc-match 'Arial:style=Bold'`. Matplotlib raises an error when the required family is missing. FFmpeg support in OpenCV is needed to decode the deposited MP4 files.

Follow [DATA.md](DATA.md) to populate `data/raw/`. The entry point resolves the selected physical GPU index to a UUID and exposes only that device to the model processes. The default physical index is 2. Choose an available index explicitly on a different machine. A missing device causes the command to stop. No other device is selected automatically.

```bash
bash run.sh check
GPU_INDEX=2 bash run.sh full
bash run.sh verify
```

Use a separate working copy to preserve an existing analysis. A full run writes processed arrays, model snapshots, estimates and figures to the working copy. It does not download or modify raw records. Individual stages can be run in this order.

| Command | Purpose | Prerequisites |
|---|---|---|
| `bash run.sh prepare` | Validate files, decode video, check timing and extract trials | All four raw inputs |
| `GPU_INDEX=2 bash run.sh train` | Fit held-out ridge models and five teacher–student pairs per fold | Prepared reaches and frames |
| `GPU_INDEX=2 bash run.sh statistics` | Estimate participant effects, controls, walking and transfer comparisons | Prepared data, trained predictions and original ankle files |
| `bash run.sh refine` | Repeat calibration, error decomposition and matched sensitivity analyses | Earlier statistical outputs and processed reaches |
| `bash run.sh figures` | Render and validate six main and three supplementary plates | All estimates, original reaching video and HDF5, prepared arrays, Arial |
| `bash run.sh verify` | Check participant sets, sample counts, error identities and file signatures | Completed run |

## Reading the output

- `results/main_contrasts.csv` gives the three main comparisons and Holm-adjusted probabilities. In the CSV files a skill of 0.01 is one percent. A difference of 0.01 is one percentage point.
- `results/personalization.csv` uses the same later movements under all five reference budgets. `refinement_summary.csv` separates calibration geometry from incremental wearable corrections.
- `results/gait_participants.csv` and `paired_walking.csv` distinguish full reference trials from the matched later-trial subsets.
- `results/TA_transfer.csv` compares source updates with a local fit on trials four and five. The offset code −1 denotes the estimated trigger alignment. The field `all_zero_shot` uses all five trials.
- `figures/` holds 190-mm-wide PDF and 600-dpi PNG plates. `models/` holds the first initialization for each network and fold and the source coefficients. The ensemble is stored as predictions in `data/processed/net.npz`.

[ANALYSIS.md](ANALYSIS.md) maps each figure to its inputs and documents the evaluation units. Individual-level records, weights and generated figures are excluded from version control. Obtain the source datasets under their respective access and reuse terms. No clinical use has been evaluated.
