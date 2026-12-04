# License scope and third-party notices

The Apache-2.0 license at the repository root applies to original reproduction glue code contributed by this project. It does not replace third-party notices or license trained weights, data, or proprietary robot geometry under Apache-2.0.

- OpenPI/Wuji model source retains its included Apache-2.0 and Gemma notices.
- The fine-tuned pi0.5 checkpoint is a model derivative; distribution/use must comply with `LICENSE_GEMMA.txt`, including Section 3.2 and the Gemma Prohibited Use Policy at https://ai.google.dev/gemma/prohibited_use_policy. It is not represented as OSI-approved open-source model weights.
- Isaac Lab retains its BSD license and additional included third-party notices.
- Wuji Hand 2 Beta2 URDF/meshes retain upstream MIT notices, commit `4c1073d0a3ad1daaf6546d219db751d8448d3888`.
- RealSense and other included assets retain their own notices.
- Tianji models are marked Proprietary upstream. The repository owner explicitly confirmed public redistribution authorization on 2026-12-04. URDF, meshes and derived USD are included under that authorization, retaining their original license status; see REDISTRIBUTION_AUTHORIZATION.json.
- LeRobot demonstrations are project-generated simulated observations and joint targets. The original dataset is released under CC BY 4.0 to the extent of the publisher's rights; see DATA_LICENSE.md and LICENSE_DATA_CC_BY_4.0.txt. This does not replace third-party source-asset terms.

Fine-tuning and portable-launcher changes are documented in the included README and validation files. No upstream endorsement is implied.
