# FC-PID and PP-CGTP

Face-Centric Poisoned Image Detection and Pseudo-Poisoning / Clean-Guided Trigger Purification for face forgery detection.

## Setup and resource handoff

Use Linux, Python 3.10 and a matching PyTorch/torchvision CUDA build, then install `requirements.txt`. Optional encoder ablations use `requirements-ablations.txt`. The supplied archives do not establish a fully locked paper environment.

Obtain a clean/poisoned FFD model from the sibling `FFDBackbone` project or its external attack pipeline. Place the attacked FFD checkpoint, ArcFace weights and MAE initialization weights in `pretrained_weight/`, or pass explicit paths. Each defense must match the attacked model; a checkpoint from one attack must not be silently substituted for another. See `pretrained_weight/README.md` and the parent interface document.

## Stage 1: FC-PID training

```bash
bash scripts/train_fc_pid.sh \
  --backdoor_method badnet \
  --model.params.poisoned_ckpt /path/to/poisoned_ffd.tar \
  --model.params.arcface_ckpt /path/to/arcface.pt \
  --train.dataset.params.root /path/to/datasets_processed \
  --test.dataset.params.root /path/to/datasets_processed_8frames
```

The default configuration is `configs/arcface_distance_for_nce.yaml`. It uses `Image_dataset` and `Image_dataset_test`, which consume cropped per-video frame directories and FF++ split JSON files. This is a different layout from the flat attack evaluation data. See `docs/DATA_LAYOUT.md` for exact paths. Training uses trusted clean faces; original triggers are not used for detector training. Checkpoints go to `checkpoints/<experiment>/ckpt/`.

## Stage 2: PP-CGTP training

```bash
bash scripts/train_pp_cgtp.sh \
  --backdoor_method badnet \
  --model.params.poisoned_ckpt /path/to/poisoned_ffd.tar \
  --model.params.stage1_checkpoint /path/to/fc_pid.tar \
  --model.params.mae_ckpt /path/to/mae_visualize_vit_base.pth \
  --model.params.arcface_ckpt /path/to/arcface.pt \
  --train.dataset.params.root /path/to/datasets_processed \
  --test.dataset.params.root /path/to/datasets_processed_8frames
```

The default configuration is `configs/arcface_distance_for_sub.yaml`, and its model is `ArcFaceDistanceVarSubPath_maefrozen`. The constructor now uses the configured attacked FFD, FC-PID and MAE paths. The tensor/module names are retained for compatibility with existing checkpoints. The original training losses and forward operations were not rewritten. The separately retained MAE teacher/poison ablation files remain optional workflows.

## Joint evaluation of original FFD, detector, purification and cascade

```bash
bash scripts/evaluate_cascade.sh \
  --attack_name badnet \
  --poisoned_ckpt /path/to/poisoned_ffd.tar \
  --stage1_checkpoint /path/to/fc_pid.tar \
  --stage2_checkpoint /path/to/pp_cgtp.tar \
  --mae_ckpt /path/to/mae_visualize_vit_base.pth \
  --arcface_ckpt /path/to/arcface.pt \
  --clean_data_dir /path/to/sampled_data/test/clean_data \
  --poisoned_data_dir /path/to/sampled_data/test/badnet_data \
  --save_dir test_cascade --num_workers 4
```

This entry point runs without `torchrun`, on `--device cuda:0` by default. `--routing_level video` preserves the existing default: average frame cosine within a video before routing. Use `--routing_level frame` for image-level routing; do not compare the two protocols as though they were identical. The classification threshold and detection threshold are separately configurable (both default to 0.5).

The evaluation computes standalone Stage 2 for all images, then selects the cascaded output by the FC-PID gate. Consequently this benchmarking script does not measure the runtime savings of a deployed selective-only purification pipeline. It exports frame/video CSV files and a JSON metric report under `<save_dir>/<attack_name>/`.

Clean inputs satisfy cosine >= threshold. For T-ASR, the original attacked FFD's correctly classified clean source samples define a common cohort for the original, purification-only and cascade outputs. Missing pairs are counted. The reverse evaluator is `test_defense_cascade_r.py` with the same resource arguments; `test_defense_cascade3.py` additionally retains visualization functionality. Legacy standalone evaluators `test_for_nce.py` and `test_for_sub*.py` are retained for existing result formats.

## Checks and publication scope

```bash
python -m unittest discover -s tests -v
```

See the parent [reproduction status](../docs/REPRODUCTION_STATUS.md). These archives contain this work's defense and some analyses, but not verified complete versions of all 16 general defense baselines. No final experiment weights or data are bundled, and GPU training has not been rerun during cleanup.
