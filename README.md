# DeFFD-Bench

Official PyTorch implementation of **DeFFD-Bench**: *Poison Detection and Purification: Face-Centric Backdoor Defense for Face Forgery Detection*.

This repository provides a unified open-source codebase for Face Forgery Detection (FFD) backdoor research, consisting of:
- **`FFD_Backdoor_Attack/`**: Clean and poisoned FFD model training across **4 backbones** (ResNet-50, EfficientNet-B0, ViT-B/16, FaceBEiT) and **16 backdoor attacks** (68 FFD models in total), together with intra-/cross-dataset attack evaluation (**Clean-AUC**, **BD-AUC**, and **T-ASR**).
- **`FC-PID_PP-CGTP/`**: Face-centric backdoor defense framework combining **FC-PID** (*Face-Centric Poisoned Image Detection*, gray-box) and **PP-CGTP** (*Pseudo-Poisoning and Clean-Guided Trigger Purification*, black-box), supporting standalone and cascaded evaluation.

---

## Highlights

- **Comprehensive FFD Backdoor Benchmark (`DeFFD-Bench`)**:
  - Covers **4 pretrained FFD backbones** (ResNet-50, EfficientNet-B0, ViT-B/16, FaceBEiT) and **16 representative backdoor attacks** (BadNet, HTBA, Sleeper Agent, Blended, WaNet, FTrojan, Adap-Blend, ReFool, SIG, CTRL, Narcissus, LIRA, SSBA, BppAttack, Adap-Patch, and FFD-specific PFF).
  - Introduces **True Attack Success Rate (T-ASR)** with clean-sample filtering to accurately measure trigger-induced misclassifications in binary FFD.
  - Evaluates intra-dataset (**FF++**) and cross-dataset (**Celeb-DF**, **DFDC**) generalization.
- **Face-Centric Backdoor Defense (`FC-PID & PP-CGTP`)**:
  - **FC-PID**: Trains solely on trusted clean face images to align intermediate features of a frozen poisoned FFD model with a pretrained **ArcFace** encoder via contrastive cosine similarity.
  - **PP-CGTP**: Employs MAE-based pseudo-poisoning simulation and clean-guided reconstruction with shared clean/purification decoders to suppress unknown triggers while preserving real/fake discriminative cues.
  - **Cascaded Pipeline**: Routes clean inputs directly through the FFD model and selectively purifies flagged poisoned inputs, balancing clean accuracy, defense efficacy, and computational overhead.

---

## Preparation

### 1. Environment and Dependencies

Requires **Linux**, **Python >= 3.10**, and **CUDA >= 11.7**.

```bash
conda create -n deffd-bench python=3.10 -y
conda activate deffd-bench

# Install PyTorch and torchvision matching your CUDA version
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117

# Install dependencies
pip install -r requirements.txt
```

Optional dependencies:
- Face/video preprocessing (`FFD_Backdoor_Attack/face_process/`): `pip install -r FFD_Backdoor_Attack/requirements-preprocessing.txt`
- Encoder ablations (`FC-PID_PP-CGTP/` with FaceNet/dlib): `pip install -r FC-PID_PP-CGTP/requirements-ablations.txt`

### 2. Data Preparation

Place all datasets under `../data/` relative to each subproject:

1. **Datasets**: Train on **FaceForensics++ (`c23`)** (`Real`, `Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`), and evaluate cross-dataset generalization on **Celeb-DF** and **DFDC**.
2. **Frame Extraction & Face Cropping**: Extract **8 frames** at equal intervals per video, detect and crop faces using **RetinaFace**, and resize cropped faces to `224 × 224`.
3. **Directory Layouts**:

- **Flat backdoor data layout** (for attack training and attack/defense evaluation):
```text
../data/sampled_data/
├── train/
│   ├── clean_data/
│   │   └── Clean-FF-Real-003-185.png
│   └── <attack_name>_data/          # Prepared mixed training set (default 10% poison rate)
└── test/
    ├── clean_data/
    │   └── Clean-FF-Face2Face-003_004-185.png
    └── <attack_name>_data/
        └── Poisoned-FF-Face2Face-003_004-185.png
```
Filename convention: `{Clean|Poisoned}-{Dataset}-{Method}-{VideoID}-{FrameIndex}.png` (`Real` = `0`, forged methods = `1`). Keep clean and triggered test images paired by `(Dataset, Method, VideoID, FrameIndex)`.

- **Per-video clean frame layout** (for FC-PID & PP-CGTP defense training):
```text
../data/datasets_processed/FF++/face_v1/
├── splits/train.json
├── original_sequences/youtube/c23/videos/<video_id>/frame/<frame_idx>.png
└── manipulated_sequences/<Deepfakes|Face2Face|FaceSwap|NeuralTextures>/c23/videos/<video_pair>/frame/<frame_idx>.png

../data/datasets_processed_8frames/FF_frames/face_v1/
├── splits/test.json
├── original_sequences/youtube/c23/videos/<video_id>/frame/<frame_idx>.png
└── manipulated_sequences/<method>/c23/videos/<video_pair>/frame/<frame_idx>.png
```
See `FC-PID_PP-CGTP/docs/DATA_LAYOUT.md` for full details.

---

## Training

### 1. Clean & Poisoned FFD Model Training (`FFD_Backdoor_Attack/`)

Hyperparameters follow the paper: `batch_size=64`, LAMB optimizer, `lr=5e-5` with cosine decay, **10 epochs** for FaceBEiT and **40 epochs** for ResNet-50 / EfficientNet-B0 / ViT-B/16.

```bash
cd FFD_Backdoor_Attack

# Train a poisoned FaceBEiT model (e.g., BadNet)
CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh \
  -c configs/train/FaceBEiT.yaml \
  --mode attack \
  --backdoor_method badnet \
  --train.dataset.params.root ../data/sampled_data/train/badnet_data \
  --test.dataset.params.root ../data/sampled_data/test/clean_data \
  --model.params.pretrained_path pretrained_weight/BEiT-1k-Face-55w.tar
```

- For **clean** training, set `--mode clean --backdoor_method None` and point `--train.dataset.params.root` to clean images.
- For other backbones, switch `-c` to `configs/train/resnet50.yaml`, `configs/train/efficientnet_b0.yaml`, or `configs/train/vit_b_16.yaml`.
- For multi-GPU training, set `NPROC_PER_NODE=<num_gpus>` and `CUDA_VISIBLE_DEVICES=0,1,...`.
- Checkpoints are saved under `FFD_Backdoor_Attack/checkpoints/<experiment>/ckpt/`.

### 2. Stage 1: FC-PID Training (`FC-PID_PP-CGTP/`)

Trained on trusted clean face images only (`batch_size=128`, LAMB, `lr=1e-4`, cosine decay, **30 epochs**).

```bash
cd FC-PID_PP-CGTP

CUDA_VISIBLE_DEVICES=0 bash scripts/train_fc_pid.sh \
  --backdoor_method badnet \
  --model.params.poisoned_ckpt /path/to/poisoned_ffd.tar \
  --model.params.arcface_ckpt pretrained_weight/arcface.pt \
  --train.dataset.params.root ../data/datasets_processed \
  --test.dataset.params.root ../data/datasets_processed_8frames
```

### 3. Stage 2: PP-CGTP Training (`FC-PID_PP-CGTP/`)

Trained on trusted clean face images only (LAMB, `lr=1e-4`, cosine decay, **50 epochs**; override `--train.batch_size 128` on A100 or adjust for GPU memory).

```bash
cd FC-PID_PP-CGTP

CUDA_VISIBLE_DEVICES=0 bash scripts/train_pp_cgtp.sh \
  --backdoor_method badnet \
  --model.params.poisoned_ckpt /path/to/poisoned_ffd.tar \
  --model.params.stage1_checkpoint /path/to/fc_pid.tar \
  --model.params.mae_ckpt pretrained_weight/mae_visualize_vit_base.pth \
  --model.params.arcface_ckpt pretrained_weight/arcface.pt \
  --train.dataset.params.root ../data/datasets_processed \
  --test.dataset.params.root ../data/datasets_processed_8frames
```

---

## Evaluation & Inference

### 1. Attack Evaluation (`FFD_Backdoor_Attack/`)

```bash
cd FFD_Backdoor_Attack

# Forward (F->R) attack evaluation
python eval_attack_f2r.py \
  --model_name BEiT_v2 \
  --attack_name badnet \
  --clean_ckpt /path/to/clean_ffd.tar \
  --poisoned_ckpt /path/to/poisoned_ffd.tar \
  --clean_data_dir ../data/sampled_data/test/clean_data \
  --poisoned_data_dir ../data/sampled_data/test/badnet_data \
  --save_dir test_results \
  --batch_size 32 --num_workers 4

# Compute Clean-AUC, BD-AUC, and T-ASR
python analyze_attack_f2r.py --result_dir test_results/BEiT_v2_0/badnet
```

For reverse ($R \rightarrow F$) attacks, use `eval_attack_r2f.py` and `analyze_attack_r2f.py`.

### 2. Defense & Cascade Evaluation (`FC-PID_PP-CGTP/`)

```bash
cd FC-PID_PP-CGTP

CUDA_VISIBLE_DEVICES=0 bash scripts/evaluate_cascade.sh \
  --attack_name badnet \
  --poisoned_ckpt /path/to/poisoned_ffd.tar \
  --stage1_checkpoint /path/to/fc_pid.tar \
  --stage2_checkpoint /path/to/pp_cgtp.tar \
  --mae_ckpt pretrained_weight/mae_visualize_vit_base.pth \
  --arcface_ckpt pretrained_weight/arcface.pt \
  --clean_data_dir ../data/sampled_data/test/clean_data \
  --poisoned_data_dir ../data/sampled_data/test/badnet_data \
  --save_dir test_cascade \
  --num_workers 4
```

- `--routing_level video` (default) averages frame cosine similarity per video before routing; use `--routing_level frame` for image-level gating (default threshold $\tau = 0.5$).
- For reverse ($R \rightarrow F$) defense evaluation, use `eval_cascade_r2f.py`.
- Run unit tests: `python -m unittest discover -s tests -v`.

---

## Results

### Poisoned Image Detection on FaceBEiT (Average across FF++, Celeb-DF, DFDC)

| Attack | Method | Setting | Detection-AUC (%) ↑ | ACC @ $\tau=0.5$ (%) ↑ |
| --- | --- | --- | :---: | :---: |
| BadNet | IBD-PSC / TED | WB / GB | 99.84 / 81.54 | 64.19 / 39.14 |
| BadNet | **FC-PID (Ours)** | GB | **99.31** | **97.15** |
| Blended | STRIP / ASSET | BB / WB | 99.26 / 100.00 | **98.25** / 89.86 |
| Blended | **FC-PID (Ours)** | GB | **99.92** | 97.47 |
| ReFool | ASSET / TED | WB / GB | 99.50 / 74.96 | 74.43 / 39.14 |
| ReFool | **FC-PID (Ours)** | GB | **99.60** | **96.41** |
| FTrojan | IBD-PSC / TeCo | WB / BB | 95.47 / 75.60 | 63.17 / 76.08 |
| FTrojan | **FC-PID (Ours)** | GB | **98.22** | **95.45** |
| Adap-Blend | STRIP / IBD-PSC | BB / WB | 98.40 / 99.99 | 96.05 / 43.02 |
| Adap-Blend | **FC-PID (Ours)** | GB | **99.46** | **96.65** |
| PFF | IBD-PSC / TED | WB / GB | 80.46 / 63.21 | 61.91 / 39.07 |
| PFF | **FC-PID (Ours)** | GB | **98.62** | **96.64** |

### Trigger Purification & Cascaded Defense on FaceBEiT (Average across FF++, Celeb-DF, DFDC)

| Attack | Defense | Clean-AUC (%) ↑ | Poison-AUC (%) ↑ | T-ASR (%) ↓ |
| --- | --- | :---: | :---: | :---: |
| ReFool | w/o Defense | 90.28 | 56.14 | 97.87 |
| ReFool | PP-CGTP (Ours) | 82.60 | 89.33 | **0.31** |
| ReFool | **FC-PID & PP-CGTP (Ours)** | **89.87** | **93.72** | 0.57 |
| FTrojan | w/o Defense | 89.94 | 45.35 | 100.00 |
| FTrojan | PP-CGTP (Ours) | 83.32 | 87.15 | **2.12** |
| FTrojan | **FC-PID & PP-CGTP (Ours)** | **89.90** | **90.11** | 4.10 |
| Adap-Blend | w/o Defense | 90.53 | 45.51 | 100.00 |
| Adap-Blend | PP-CGTP (Ours) | 83.64 | 90.97 | **0.17** |
| Adap-Blend | **FC-PID & PP-CGTP (Ours)** | **90.05** | **91.99** | 2.51 |
| PFF | w/o Defense | 89.92 | 46.52 | 99.30 |
| PFF | PP-CGTP (Ours) | 82.26 | 79.55 | **11.39** |
| PFF | **FC-PID & PP-CGTP (Ours)** | **90.30** | **88.27** | 14.54 |

---

## Acknowledgement

This codebase is built upon [FFDBackbone](https://github.com/zhenglab/FFDBackbone), [BackdoorBench](https://github.com/SCLBD/BackdoorBench), [ArcFace](https://github.com/deepinsight/insightface), [MAE](https://github.com/facebookresearch/mae), and [PFF](https://github.com/LiangJJ-2000/PFF). Third-party components retain their original licenses; see `THIRD_PARTY_NOTICES.md` for details.
