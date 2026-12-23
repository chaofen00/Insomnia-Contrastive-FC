# Insomnia Contrastive FC

Analysis and figure code for *Cortical and thalamic hierarchies characterize individual connectome variation in insomnia*.

## Overview

We examined how individual differences in resting-state functional connectivity relate to symptoms, cortical gradients and thalamocortical coupling. The primary analysis included 90 patients with insomnia and 95 healthy controls.

## Repository contents

- [analysis/](analysis/): Study analyses and sensitivity checks requiring restricted inputs.
- [figures/](figures/): Individual panel scripts and figure assembly.
- [FIGURE_INDEX.csv](FIGURE_INDEX.csv): Panel inputs and access requirements.

## Reproduce the figures

Extract the companion `Data.zip` so that `Data/` and this repository are sibling folders. In a clean Python 3.12 environment, run from the repository root:

```bash
python -m pip install -r requirements.txt
python verify.py
python render.py --panel F4c --out rendered
```

Omit `--panel F4c` to render all 41 public panels. Figures 1b and 3h require individual observations, which are not shared. See [ANALYSIS.md](ANALYSIS.md) for data paths, dependencies and analysis details.

## Citation

**Software:** Chaofeng Qin. *Insomnia Contrastive FC*. See [CITATION.cff](CITATION.cff).

**Manuscript:** Qin C, Li J, Liu Z, Wang Y, Li W, Yang J, Jiang G, Pleger B, Wang BA, Li S. *Cortical and thalamic hierarchies characterize individual connectome variation in insomnia*.

## License

The code is released under the [MIT License](LICENSE). The dataset and third-party resources have separate terms.
