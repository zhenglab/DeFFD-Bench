# FFD_Backdoor_Attack

Clean and poisoned face forgery detection model training, attack evaluation and data preparation for DeFFD-Bench.

## Setup

Use Python 3.10 on Linux and install the matching PyTorch/torchvision CUDA build first:

```bash
python -m pip install -r requirements.txt
```

Optional face/video preprocessing has additional dependencies in `requirements-preprocessing.txt`. PFF and SSBA have their own requirements and external resources. `docs/original_environment.txt` preserves the original attack environment dump for reference; it is not the cleaned installation list.

## Data

The flat backdoor-data convention is:

```text
../data/sampled_data/
  train/clean_data/Clean-FF-Real-003-185.png
  train/badnet_data/...
  test/clean_data/...
  test/badnet_data/Poisoned-FF-Face2Face-003_004-185.png
```

Filenames encode `Clean|Poisoned-Dataset-Method-VideoID-FrameIndex.png`. `Real` is label 0; the other manipulation methods are label 1 for evaluation. Keep clean and triggered counterparts paired by dataset, method, video ID and frame ID. Use the same split definitions across projects and record any missing pairs.

`scripts/sample_clean_data.py` samples previously cropped per-video face frames, not raw videos. Use `--help` to configure raw/cropped roots and split locations. Its output is the flat directory above. The retained `face_process/` and `PFF/` contain additional preprocessing implementations; they may require external detection/landmark weights.

The legacy generator factories implement `badnet`, `blended`, `refool`, `sig`, `ftrojann` (the spelling used in code), `ctrl` and `pff`. They are not a complete interface to all 16 paper attacks. `generate_bd_data_lyj.py` creates an all-triggered training pool (`*_alldata`); its `poison_indices` are not used to subsample within `poison()`. The current `generate_bd_data.py` is also an experimental variant. Do not treat the `--poison_ratio` argument alone as proof of a 10% final training mixture. Prepare and verify the exact mixed dataset for each attack, or use the attack's separate original pipeline.

## Model training

Place backbone initialization weights under `pretrained_weight/`; see that directory's README. The following example consumes an already prepared mixed training directory:

```bash
bash scripts/train.sh -c configs/train/FaceBEiT.yaml \
  --mode attack --backdoor_method badnet \
  --train.dataset.params.root /path/to/mixed_badnet_train \
  --test.dataset.params.root /path/to/clean_test \
  --model.params.pretrained_path /path/to/BEiT-1k-Face-55w.tar
```

For clean training, use `--mode clean --backdoor_method None` and point the training root to clean images. Other backbones use `configs/train/resnet50.yaml`, `efficientnet_b0.yaml`, and `vit_b_16.yaml`. Xception is retained as an optional architecture. YAML keys can be overridden with `--dotted.key value`; dependent `${...}` references remain dynamic after overrides.

Important dataset distinction: `BD_dataset` reads the supplied mixture directly and does not resample based on `p_rate`. The current `BD_dataset_VarPR` is a clean-label variant selecting Poisoned-Real samples. `BD_dataset_Reverse` selects Poisoned-Real and assigns target Fake labels. These classes have different protocols; retain the exact dataset class and configuration when comparing experiments.

The example wrapper runs one process with `torchrun --standalone`. Set `NPROC_PER_NODE` for multiple local GPUs and use `CUDA_VISIBLE_DEVICES` to select devices. Checkpoints are written under `checkpoints/<experiment>/ckpt/`.

## Attack evaluation

```bash
python eval_attack_f2r.py --model_name BEiT_v2 --attack_name badnet \
  --clean_ckpt /path/to/clean_ffd.tar \
  --poisoned_ckpt /path/to/poisoned_ffd.tar \
  --clean_data_dir /path/to/clean_test \
  --poisoned_data_dir /path/to/badnet_test \
  --save_dir test_results --batch_size 32 --num_workers 4

python analyze_attack_f2r.py --result_dir test_results/BEiT_v2_0/badnet
```

`eval_attack_f2r.py` is the forward Fake-to-Real evaluator. `eval_attack_r2f.py` and `analyze_attack_r2f.py` retain the reverse-direction workflow. Read `--help` and use matching original/triggered data; legacy analyses include additional exploratory statistics. The defense project's `eval_cascade_f2r.py` explicitly defines a shared original-model clean-correct cohort for before/after T-ASR comparisons.

## Resources and release status

The archive has no trained FFD checkpoints. External attacks with learned generators need their matching trigger/generator assets as well as the FFD checkpoint. The generated `model_manifest.csv` is an unfilled 64-combination inventory template, not a claim that those models are included or validated. Optional `CLPBA_SOURCE_EVAL_GUIDE.md` describes source-selection analyses beyond the main 16-attack table. Check the parent `docs/REPRODUCTION_STATUS.md` before public release.
