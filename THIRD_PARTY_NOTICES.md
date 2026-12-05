# Third-Party Notices

This repository includes a bundled copy of an upstream open-source project alongside original environment code (`physics_environments/`).

## Stoix

- **Upstream Repository:** [EdanToledo/Stoix](https://github.com/EdanToledo/Stoix)
- **Copyright:** Copyright 2024 Edan Toledo
- **License:** Apache License, Version 2.0 (see [`Stoix/LICENSE`](Stoix/LICENSE))
- **Location:** `Stoix/`
- **Summary of Modifications (Apache-2.0 § 4(b)):**
  - Removed `Stoix/docs/images/` (13.9 MB of upstream README images, unreferenced by code or configs) to reduce repository size; original documentation remains available at [EdanToledo/Stoix](https://github.com/EdanToledo/Stoix).
  - Added custom Hydra Jumanji environment configuration files targeting `physics_environments` (`cart_n_pendulum-v1`):
    - `Stoix/stoix/configs/env/jumanji/cart_1_pendulum.yaml`
    - `Stoix/stoix/configs/env/jumanji/cart_2_pendulum.yaml`
    - `Stoix/stoix/configs/env/jumanji/cart_3_pendulum.yaml`
    - `Stoix/stoix/configs/env/jumanji/cart_4_pendulum.yaml`
    - `Stoix/stoix/configs/env/jumanji/cart_5_pendulum.yaml`
    - `Stoix/stoix/configs/env/jumanji/cart_6_pendulum.yaml`
