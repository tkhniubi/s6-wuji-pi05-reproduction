# Wuji upstream asset notice

This directory contains a pinned subset of the public Wuji Technology
`wuji-description` repository:

- Upstream repository: <https://github.com/wuji-technology/wuji-description.git>
- Commit: `4c1073d0a3ad1daaf6546d219db751d8448d3888`
- Vendored runtime subset: `hand2/hand2_beta2/body/usd/right_with_mount/`
- Vendored mechanical references: the Beta2 right-mount STEP and PDF under
  `hand2/hand2_beta2/attachment/`
- Entrypoint: `wujihand2_beta2.usd`
- Upstream license: MIT; the original `LICENSE` is copied beside this notice.
- Lock manifest: `assets/manifests/upstream_assets.lock.json`

The pinned upstream commit has no separate `NOTICE` file. This project-created
notice records provenance; it must not be represented as an upstream notice.
The upstream copyright and MIT permission notice must be retained when this
asset or a substantial portion of it is redistributed.

The `right_with_mount` directory is copied as one self-contained unit. Do not
move only its entrypoint: the files under `configuration/` and `textures/` are
part of the asset.

The right-mount STEP/PDF are the Wuji-side interface references. They do not
define the Tianji flange, camera bracket, fastener engagement, or a released
Tianji-to-Wuji manufacturing design.
