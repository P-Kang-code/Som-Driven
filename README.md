# Som-Driven

Minimal downstream model code for somatosensory-driven state estimation in hand–object interaction. The implementation combines conditional diffusion, grouped Gaussian-process residual correction, a learned contact-based pose proposal, and signed-distance-field (SDF) pose refinement.

# Code layout

| File | Role |
| --- | --- |
| [diffusion.py](Scripts/diffusion.py) | Conditional transformer diffusion model and DDIM sampling. |
| [gp.py](Scripts/gp.py) | GP feature construction, grouped residual models, rotation operations, and correction utilities. |
| [proposal.py](Scripts/proposal.py) | Contact-based pose proposal network and predicted gain distributions. |
| [physics.py](Scripts/physics.py) | SDF loading, contact selection, pose optimization, blending, and physical-update acceptance checks. |
| [train.py](Scripts/train.py) | Sequential training of the diffusion model, three grouped GPs, and proposal network. |
| [requirements.txt](Scripts/requirements.txt) | Python package dependencies. |

