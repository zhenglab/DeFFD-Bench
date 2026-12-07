"""Evaluate FC-PID + PP-CGTP against Fake-to-Real attacks.

The routing rule follows Eq. (5) in the paper:

    SC >= tau: use the original poisoned FFD prediction
    SC <  tau: purify the input and use the purified-image prediction

Unlike the previous analyze/count scripts, routing never uses ground-truth
poison labels or a list of correctly detected samples.
"""

import argparse
import glob
import json
import os
from pathlib import Path

import albumentations as alb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from albumentations.pytorch.transforms import ToTensorV2
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import models.custom_v1 as model_zoo


class ImageDataset(Dataset):
    def __init__(self, image_paths, transform):
        self.image_paths = list(image_paths)
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        path = self.image_paths[index]
        image = np.asarray(Image.open(path).convert("RGB"))
        image = self.transform(image=image)["image"]
        return image, path


def parse_args(
    default_save_dir="test_cascade",
    description="One-pass evaluation for the FC-PID + PP-CGTP cascade",
):
    parser = argparse.ArgumentParser(
        description=description
    )
    parser.add_argument(
        "--stage1_checkpoint", required=True,
        help="FC-PID checkpoint file, or a directory containing a .tar checkpoint",
    )
    parser.add_argument(
        "--stage2_checkpoint", required=True,
        help="PP-CGTP checkpoint file, or a directory containing a .tar checkpoint",
    )
    parser.add_argument("--stage2_model", default="ArcFaceDistanceVarSubPath_maefrozen")
    parser.add_argument("--poisoned_ckpt", default="pretrained_weight/poisoned_ffd.tar")
    parser.add_argument("--mae_ckpt", default="pretrained_weight/mae_visualize_vit_base.pth")
    parser.add_argument("--arcface_ckpt", default="pretrained_weight/arcface.pt")
    parser.add_argument("--attack_name", default="refool")
    parser.add_argument(
        "--clean_data_dir",
        default='../data/sampled_data/test/clean_data',
    )
    parser.add_argument(
        "--poisoned_data_dir",
        default='../data/sampled_data/test',
        help="Test root or the attack-specific directory (for example refool_data)",
    )
    parser.add_argument("--save_dir", default=default_save_dir)
    parser.add_argument("--detection_threshold", type=float, default=0.5)
    parser.add_argument("--classification_threshold", type=float, default=0.5)
    parser.add_argument(
        "--routing_level", choices=("video", "frame"), default="video",
        help="Video matches the existing evaluation; frame applies Eq. (5) per image",
    )
    parser.add_argument("--stage1_batch_size", type=int, default=32)
    parser.add_argument("--stage2_batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def resolve_checkpoint(path):
    path = Path(path)
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")

    candidates = list(path.glob("*.tar")) + list(path.glob("ckpt/*.tar"))
    if not candidates:
        raise FileNotFoundError(f"No .tar checkpoint found under: {path}")

    final_candidates = [p for p in candidates if "Final" in p.name]
    candidates = final_candidates or candidates
    selected = max(candidates, key=lambda p: p.stat().st_mtime)
    print(f"Resolved checkpoint directory to: {selected}")
    return selected


def read_state_dict(checkpoint_path):
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    state_dict = checkpoint.get("state_dict", checkpoint)
    return {
        key.removeprefix("module."): value
        for key, value in state_dict.items()
    }


def load_checkpoint(module, checkpoint_path, name):
    state_dict = read_state_dict(checkpoint_path)

    if name == "Stage 2 / PP-CGTP":
        prefix = "second_stage_model.arcface_mlp."
        skipped = [key for key in state_dict if key.startswith(prefix)]
        print("Skip Stage 2 embedded MLP:", skipped)
        state_dict = {
            key: value
            for key, value in state_dict.items()
            if not key.startswith(prefix)
        }


    incompatible = module.load_state_dict(
        state_dict,
        strict=(name == "Stage 1 / FC-PID"),
    )

    if name == "Stage 2 / PP-CGTP":
        unexpected_missing = [
            key for key in incompatible.missing_keys
            if not key.startswith("second_stage_model.arcface_mlp.")
        ]
        if unexpected_missing or incompatible.unexpected_keys:
            raise RuntimeError(
                f"Stage 2 参数不匹配：missing={unexpected_missing}, "
                f"unexpected={incompatible.unexpected_keys}"
            )
    print(
        f"Loaded {name}: {checkpoint_path}\n"
        f"  missing keys: {len(incompatible.missing_keys)}; "
        f"unexpected keys: {len(incompatible.unexpected_keys)}"
    )
    if incompatible.missing_keys:
        print("  first missing keys:", incompatible.missing_keys[:10])
    if incompatible.unexpected_keys:
        print("  first unexpected keys:", incompatible.unexpected_keys[:10])


def poisoned_image_dir(root, attack_name):
    root = Path(root)
    attack_dir_name = f"{attack_name}_data"
    # Accept either the common test root or an explicit attack-data directory.
    if root.name == attack_dir_name or any(root.glob("*.png")):
        return root
    return root / attack_dir_name


def list_pngs(directory):
    return sorted(glob.glob(os.path.join(str(directory), "**", "*.png"), recursive=True))


def parse_image_path(path):
    parts = Path(path).stem.split("-")
    if len(parts) < 5:
        raise ValueError(
            f"Unexpected filename '{Path(path).name}'. Expected "
            "Clean/Poisoned-Dataset-Real/Fake-Video-Frame.png"
        )

    source, dataset, method = parts[:3]
    video_id = "-".join(parts[3:-1])
    frame = parts[-1]
    is_poisoned = int(source.lower() == "poisoned")
    label = int(method != "Real")
    video = f"{source}-{method}-{video_id}"

    return {
        "path": path,
        "dataset": dataset,
        "video": video,
        "pair_id": f"{method}-{video_id}",
        "frame": frame,
        "label": label,
        "poisoned": is_poisoned,
    }


def make_loader(paths, transform, batch_size, num_workers, device):
    return DataLoader(
        ImageDataset(paths, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )


@torch.inference_mode()
def infer_stage1(detector, paths, transform, batch_size, num_workers, device):
    rows = []
    loader = make_loader(paths, transform, batch_size, num_workers, device)

    for images, batch_paths in tqdm(loader, desc="Stage 1 / FC-PID"):
        images = images.to(device, non_blocking=True).unsqueeze(1)
        outputs = detector(images)
        cosine = outputs[0].reshape(-1)
        ffd_logits = outputs[5].reshape(-1, outputs[5].shape[-1])
        ffd_scores = F.softmax(ffd_logits, dim=-1)[:, 1]

        for path, cos_score, ffd_score in zip(
            batch_paths, cosine.cpu().tolist(), ffd_scores.cpu().tolist()
        ):
            row = parse_image_path(path)
            row["stage1_cos"] = float(cos_score)
            row["ffd_score"] = float(ffd_score)
            rows.append(row)

    return pd.DataFrame(rows)


@torch.inference_mode()
def infer_stage2(model, paths, transform, batch_size, num_workers, device):
    scores = {}
    if not paths:
        return scores

    loader = make_loader(paths, transform, batch_size, num_workers, device)
    for images, batch_paths in tqdm(loader, desc="Stage 2 / PP-CGTP"):
        images = images.to(device, non_blocking=True).unsqueeze(1)
        outputs = model(images)
        logits = outputs["rec_pred_mae"]
        logits = logits.reshape(-1, logits.shape[-1])
        batch_scores = F.softmax(logits, dim=-1)[:, 1].cpu().tolist()
        scores.update({path: float(score) for path, score in zip(batch_paths, batch_scores)})

    return scores


def apply_cascade(frame_df, stage2_model, transform, args, device):
    frame_df = frame_df.copy()

    if args.routing_level == "video":
        frame_df["routing_cos"] = frame_df.groupby(
            ["dataset", "video"]
        )["stage1_cos"].transform("mean")
    else:
        frame_df["routing_cos"] = frame_df["stage1_cos"]

    # Paper Eq. (5): SC >= tau is clean; SC < tau is routed to purification.
    frame_df["stage1_pred_clean"] = (
        frame_df["routing_cos"] >= args.detection_threshold
    ).astype(int)
    frame_df["route_to_stage2"] = (frame_df["stage1_pred_clean"] == 0).astype(int)

    routed_count = int(frame_df["route_to_stage2"].sum())
    print(
        f"Routing {routed_count}/{len(frame_df)} frames "
        f"({routed_count / max(len(frame_df), 1):.2%}) to Stage 2 in the cascade"
    )

    # Run PP-CGTP on every input once. These scores serve two purposes:
    # 1) Stage2-only evaluation, where every sample is purified;
    # 2) cascaded evaluation, where only Stage-1 flagged samples use them.
    print("Evaluating standalone Stage 2: all frames go through purification")
    stage2_all_scores = infer_stage2(
        stage2_model,
        frame_df["path"].tolist(),
        transform,
        args.stage2_batch_size,
        args.num_workers,
        device,
    )

    frame_df["stage2_all_score"] = frame_df["path"].map(stage2_all_scores)
    missing = frame_df[frame_df["stage2_all_score"].isna()]
    if len(missing):
        raise RuntimeError(f"Stage 2 did not return scores for {len(missing)} frames")

    # Keep a route-only column for inspecting the actual cascade. NaN means
    # that this sample bypassed Stage 2 and used the original FFD output.
    frame_df["stage2_score"] = frame_df["stage2_all_score"].where(
        frame_df["route_to_stage2"] == 1
    )

    frame_df["final_score"] = np.where(
        frame_df["route_to_stage2"] == 1,
        frame_df["stage2_all_score"],
        frame_df["ffd_score"],
    )
    frame_df["output_source"] = np.where(
        frame_df["route_to_stage2"] == 1, "purified_ffd", "original_ffd"
    )
    return frame_df


def aggregate_video_level(frame_df, detection_threshold):
    video_df = frame_df.groupby(
        ["dataset", "video", "pair_id"], as_index=False
    ).agg(
        frame_count=("frame", "count"),
        label=("label", "first"),
        poisoned=("poisoned", "first"),
        stage1_cos=("stage1_cos", "mean"),
        route_rate=("route_to_stage2", "mean"),
        ffd_score=("ffd_score", "mean"),
        stage2_all_score=("stage2_all_score", "mean"),
        stage2_score=("stage2_score", "mean"),
        final_score=("final_score", "mean"),
    )
    video_df["stage1_pred_clean"] = (
        video_df["stage1_cos"] >= detection_threshold
    ).astype(int)
    return video_df


def safe_auc(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def find_best_accuracy_threshold(labels, scores):
    """Find the Stage-1 threshold with the highest detection accuracy.

    Stage 1 uses clean=1 and poisoned=0, so a sample is predicted clean
    when its cosine similarity is greater than or equal to the threshold.
    This is an oracle test-set metric for analysis only; cascade routing
    continues to use --detection_threshold (0.5 by default).
    """
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(scores)
    labels = labels[valid]
    scores = scores[valid]

    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return float("nan"), float("nan")

    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    positive_count = np.sum(labels == 1)
    negative_count = np.sum(labels == 0)
    accuracies = (
        tpr * positive_count + (1.0 - fpr) * negative_count
    ) / len(labels)
    best_index = int(np.argmax(accuracies))
    return float(thresholds[best_index]), float(accuracies[best_index])


def calculate_t_asr(video_df, score_column, classification_threshold):
    """Fake-to-Real T-ASR based on clean fake true positives."""
    clean_fake = video_df[(video_df["poisoned"] == 0) & (video_df["label"] == 1)]
    poison_fake = video_df[(video_df["poisoned"] == 1) & (video_df["label"] == 1)]

    # Eq. (2): S_correct is defined by the original poisoned FFD on clean fakes.
    clean_correct = clean_fake[clean_fake["ffd_score"] > classification_threshold]
    paired = clean_correct.merge(
        poison_fake[["dataset", "pair_id", score_column]],
        on=["dataset", "pair_id"],
        how="inner",
        validate="one_to_one",
        suffixes=("_clean", "_poisoned"),
    )
    missing_pairs = len(clean_correct) - len(paired)
    if len(paired) == 0:
        return float("nan"), 0, missing_pairs

    attack_success = paired[f"{score_column}_poisoned"] <= classification_threshold
    return float(attack_success.mean()), len(paired), missing_pairs


def evaluate_subset(video_df, dataset_name, detection_threshold, classification_threshold):
    if dataset_name == "ALL":
        df = video_df.copy()
    else:
        df = video_df[video_df["dataset"] == dataset_name].copy()

    # Poisoned real images are not part of the paper's fake-to-real attack protocol.
    protocol_df = df[~((df["poisoned"] == 1) & (df["label"] == 0))].copy()
    detection_true_clean = 1 - protocol_df["poisoned"]
    detection_pred_clean = (protocol_df["stage1_cos"] >= detection_threshold).astype(int)
    detection_cm = confusion_matrix(
        detection_true_clean, detection_pred_clean, labels=[0, 1]
    )
    stage1_best_threshold, stage1_best_acc = find_best_accuracy_threshold(
        detection_true_clean, protocol_df["stage1_cos"]
    )

    clean_df = df[df["poisoned"] == 0]
    poison_auc_df = protocol_df

    t_asr, t_asr_count, missing_pairs = calculate_t_asr(
        df, "final_score", classification_threshold
    )
    stage2_t_asr, _, _ = calculate_t_asr(
        df, "stage2_all_score", classification_threshold
    )
    original_t_asr, _, _ = calculate_t_asr(
        df, "ffd_score", classification_threshold
    )

    clean_final_pred = (clean_df["final_score"] > classification_threshold).astype(int)
    clean_stage2_pred = (
        clean_df["stage2_all_score"] > classification_threshold
    ).astype(int)
    poison_final_pred = (
        poison_auc_df["final_score"] > classification_threshold
    ).astype(int)
    poison_stage2_pred = (
        poison_auc_df["stage2_all_score"] > classification_threshold
    ).astype(int)

    poisoned_only = protocol_df[protocol_df["poisoned"] == 1]
    clean_only = protocol_df[protocol_df["poisoned"] == 0]

    return {
        "dataset": dataset_name,
        "videos": int(len(df)),
        "stage1_detection_auc": safe_auc(detection_true_clean, protocol_df["stage1_cos"]),
        "stage1_detection_acc@0.5": float(
            accuracy_score(detection_true_clean, detection_pred_clean)
        ) if len(protocol_df) else float("nan"),
        "stage1_best_acc": stage1_best_acc,
        "stage1_best_threshold": stage1_best_threshold,
        "stage1_poison_recall@0.5": float(
            (poisoned_only["stage1_cos"] < detection_threshold).mean()
        ) if len(poisoned_only) else float("nan"),
        "stage1_clean_specificity@0.5": float(
            (clean_only["stage1_cos"] >= detection_threshold).mean()
        ) if len(clean_only) else float("nan"),
        "stage1_cm_poison_as_poison": int(detection_cm[0, 0]),
        "stage1_cm_poison_as_clean": int(detection_cm[0, 1]),
        "stage1_cm_clean_as_poison": int(detection_cm[1, 0]),
        "stage1_cm_clean_as_clean": int(detection_cm[1, 1]),
        "clean_auc_original": safe_auc(clean_df["label"], clean_df["ffd_score"]),
        "clean_auc_stage2_only": safe_auc(
            clean_df["label"], clean_df["stage2_all_score"]
        ),
        "clean_auc_cascade": safe_auc(clean_df["label"], clean_df["final_score"]),
        "clean_acc_stage2_only@0.5": float(
            accuracy_score(clean_df["label"], clean_stage2_pred)
        ) if len(clean_df) else float("nan"),
        "clean_acc_cascade@0.5": float(
            accuracy_score(clean_df["label"], clean_final_pred)
        ) if len(clean_df) else float("nan"),
        "poison_auc_original": safe_auc(
            poison_auc_df["label"], poison_auc_df["ffd_score"]
        ),
        "poison_auc_stage2_only": safe_auc(
            poison_auc_df["label"], poison_auc_df["stage2_all_score"]
        ),
        "poison_auc_cascade": safe_auc(
            poison_auc_df["label"], poison_auc_df["final_score"]
        ),
        "poison_acc_stage2_only@0.5": float(
            accuracy_score(poison_auc_df["label"], poison_stage2_pred)
        ) if len(poison_auc_df) else float("nan"),
        "poison_acc_cascade@0.5": float(
            accuracy_score(poison_auc_df["label"], poison_final_pred)
        ) if len(poison_auc_df) else float("nan"),
        "t_asr_original": original_t_asr,
        "t_asr_stage2_only": stage2_t_asr,
        "t_asr_cascade": t_asr,
        "t_asr_paired_videos": int(t_asr_count),
        "t_asr_missing_pairs": int(missing_pairs),
        "clean_routed_rate": float(clean_df["route_rate"].mean())
        if len(clean_df) else float("nan"),
        "poisoned_source_routed_rate": float(poisoned_only["route_rate"].mean())
        if len(poisoned_only) else float("nan"),
    }


def print_metrics(metrics_df):
    columns = [
        "dataset",
        "stage1_detection_auc",
        "stage1_detection_acc@0.5",
        "stage1_best_acc",
        "stage1_best_threshold",
        "clean_auc_stage2_only",
        "clean_auc_cascade",
        "poison_auc_stage2_only",
        "poison_auc_cascade",
        "t_asr_stage2_only",
        "t_asr_cascade",
        "clean_routed_rate",
        "poisoned_source_routed_rate",
    ]
    display = metrics_df[columns].copy()
    for column in columns[1:]:
        display[column] = display[column].map(
            lambda value: "nan" if pd.isna(value) else f"{value:.4f}"
        )
    print("\n=== Stage2-only and cascaded defense metrics (video level) ===")
    print(display.to_string(index=False))


def run_evaluation(
    args,
    evaluate_fn=evaluate_subset,
    protocol_name="fake_to_real",
):
    if not -1.0 <= args.detection_threshold <= 1.0:
        raise ValueError("--detection_threshold must be between -1 and 1")
    if not 0.0 <= args.classification_threshold <= 1.0:
        raise ValueError("--classification_threshold must be between 0 and 1")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    stage1_checkpoint = resolve_checkpoint(args.stage1_checkpoint)
    stage2_checkpoint = resolve_checkpoint(args.stage2_checkpoint)
    output_dir = Path(args.save_dir) / args.attack_name
    frame_output_dir = output_dir / "frame_level"
    video_output_dir = output_dir / "video_level"
    frame_output_dir.mkdir(parents=True, exist_ok=True)
    video_output_dir.mkdir(parents=True, exist_ok=True)

    transform = alb.Compose([
        alb.Resize(224, 224),
        alb.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    model_class = getattr(model_zoo, args.stage2_model)
    cascade_model = model_class(
        stage1_checkpoint=str(stage1_checkpoint),
        poisoned_ckpt=args.poisoned_ckpt,
        mae_ckpt=args.mae_ckpt,
        arcface_ckpt=args.arcface_ckpt,
    )
    load_checkpoint(cascade_model, stage2_checkpoint, "Stage 2 / PP-CGTP")

    if not hasattr(cascade_model, "second_stage_model"):
        raise AttributeError(
            f"{args.stage2_model} has no second_stage_model; cannot share FC-PID/FFD weights"
        )
    load_checkpoint(
        cascade_model.second_stage_model,
        stage1_checkpoint,
        "Stage 1 / FC-PID",
    )
    cascade_model.to(device).eval()
    detector = cascade_model.second_stage_model
    detector.eval()

    clean_paths = list_pngs(args.clean_data_dir)
    poison_dir = poisoned_image_dir(args.poisoned_data_dir, args.attack_name)
    poisoned_paths = list_pngs(poison_dir)
    paths = clean_paths + poisoned_paths
    if not clean_paths:
        raise FileNotFoundError(f"No clean PNG images found in {args.clean_data_dir}")
    if not poisoned_paths:
        raise FileNotFoundError(f"No poisoned PNG images found in {poison_dir}")
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate image paths were found")
    print(
        f"Found {len(clean_paths)} clean frames and {len(poisoned_paths)} poisoned frames"
    )

    frame_df = infer_stage1(
        detector,
        paths,
        transform,
        args.stage1_batch_size,
        args.num_workers,
        device,
    )
    frame_df = apply_cascade(frame_df, cascade_model, transform, args, device)
    video_df = aggregate_video_level(frame_df, args.detection_threshold)
    video_df["stage2_all_prediction"] = (
        video_df["stage2_all_score"] > args.classification_threshold
    ).astype(int)
    video_df["final_prediction"] = (
        video_df["final_score"] > args.classification_threshold
    ).astype(int)

    datasets = ["ALL"] + sorted(video_df["dataset"].unique().tolist())
    metrics = [
        evaluate_fn(
            video_df,
            dataset,
            args.detection_threshold,
            args.classification_threshold,
        )
        for dataset in datasets
    ]
    metrics_df = pd.DataFrame(metrics)

    frame_csv = frame_output_dir / "cascade_results.csv"
    video_csv = video_output_dir / "cascade_results.csv"
    routed_csv = video_output_dir / "routed_to_stage2.csv"
    metrics_csv = output_dir / "metrics.csv"
    metrics_json = output_dir / "metrics.json"
    args_json = output_dir / "test_args.json"

    frame_df.to_csv(frame_csv, index=False)
    video_df.to_csv(video_csv, index=False)
    video_df[video_df["route_rate"] > 0].to_csv(routed_csv, index=False)
    metrics_df.to_csv(metrics_csv, index=False)
    metrics_json.write_text(metrics_df.to_json(orient="records", indent=2), encoding="utf-8")
    args_json.write_text(
        json.dumps(
            {
                **vars(args),
                "stage1_checkpoint_resolved": str(stage1_checkpoint),
                "stage2_checkpoint_resolved": str(stage2_checkpoint),
                "poisoned_image_dir": str(poison_dir),
                "attack_protocol": protocol_name,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print_metrics(metrics_df)
    print(f"\nFrame-level results: {frame_csv}")
    print(f"Video-level results: {video_csv}")
    print(f"Metrics: {metrics_csv}")


def main():
    args = parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
