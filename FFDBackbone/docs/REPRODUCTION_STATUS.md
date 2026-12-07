# Reproduction status after source cleanup

## Available source workflows

- Four main FFD backbones: ResNet, EfficientNet, ViT, FaceBEiT, plus optional Xception.
- Training and forward/reverse attack evaluation on pre-generated datasets.
- Several trigger-generation helpers, PFF and SSBA source material.
- FC-PID training, PP-CGTP training, standalone and gated cascade evaluation.
- Original analysis utilities with distinct purposes; experimental variants are not asserted to be identical protocols.

## Items still required from the experiment owners

1. Original-data access instructions, exact split manifests and trusted defense-training subset IDs. No dataset contents are included.
2. Backbone initialization, ArcFace and MAE weights with valid downloads, hashes and usage terms. Some were removed before the input archives were supplied.
3. The 64 attacked FFD checkpoints, four clean references and corresponding test-trigger/generator assets. The inventory CSV is a template only.
4. Matching trained detector/purifier weights for reported defenses.
5. Separate implementations and exact FFD adaptations for attacks not implemented in the retained generator factories. A general FFD training script cannot replace a training-controlled attack procedure.
6. General defense baseline implementations/configs supporting the benchmark claims. These two archives do not include a verified complete baseline collection.
7. Table/figure-to-command mapping, final configs, seeds, complete raw score outputs, hardware/runtime records and a server environment lockfile after validation.
8. Project license and complete upstream notices. The included MAE license is non-commercial; do not label all bundled components under a newly selected blanket license without resolving their individual terms.

## Specific source findings preserved for review

- `BD_dataset` accepts extra config keys but does not use `p_rate` to mix samples. Use a prepared mixture.
- `BD_dataset_VarPR` currently implements clean-label Poisoned-Real selection, despite its generic file name. It is not interchangeable with the standard flipped-label training dataset.
- `generate_bd_data_lyj.py` intentionally or historically generates every training image with a trigger even though it accepts poisoning-rate arguments. Other generation variants also need protocol review before they become public recipes.
- Some analysis/tests in the input archive target source revisions that are not included. Those unmatched tests are listed in `cleanup_removed_files.json`; they were not represented as passing checks.
- The old offline PFF OpenCV installer references a wheel removed during large-file filtering. Its model file remains, but the offline installer requires the original wheel to be restored.
- The main cascade evaluation computes purification for every input to report standalone purification and cascade metrics in one run. Its timing is not deployment timing.

## Validation boundary

See `validation_report.json` for checks actually performed. Syntax and host-side regression checks do not establish CUDA compatibility, checkpoint compatibility on real tensors, attack strength, or numerical reproduction of the paper. The local review host has no PyTorch/GPU experiment stack or training data.
