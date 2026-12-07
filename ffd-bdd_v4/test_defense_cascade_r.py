"""Evaluate FC-PID + PP-CGTP against Real-to-Fake attacks.

Attack protocol:
    clean source class: Real (label 0)
    attack target class: Fake (label 1)

Stage-1 detection is unchanged: high cosine means clean and low cosine means
poisoned. Stage2-only purifies every input, while the cascade purifies only
inputs whose Stage-1 cosine is below the configured detection threshold.
"""

from sklearn.metrics import accuracy_score, confusion_matrix

import test_defense_cascade as common


def calculate_reverse_t_asr(video_df, score_column, classification_threshold):
    """Real-to-Fake T-ASR based on clean-real true negatives.

    S_correct contains clean Real videos correctly classified as Real by the
    original poisoned FFD model. An attack succeeds when the corresponding
    poisoned Real video is classified as Fake by the evaluated output branch.
    """
    clean_real = video_df[
        (video_df["poisoned"] == 0) & (video_df["label"] == 0)
    ]
    poisoned_real = video_df[
        (video_df["poisoned"] == 1) & (video_df["label"] == 0)
    ]

    # Original FFD prediction rule: score > threshold is Fake; otherwise Real.
    # Therefore these samples are the original clean true negatives (TN).
    clean_true_negatives = clean_real[
        clean_real["ffd_score"] <= classification_threshold
    ]
    paired = clean_true_negatives.merge(
        poisoned_real[["dataset", "pair_id", score_column]],
        on=["dataset", "pair_id"],
        how="inner",
        validate="one_to_one",
        suffixes=("_clean", "_poisoned"),
    )
    missing_pairs = len(clean_true_negatives) - len(paired)
    if len(paired) == 0:
        return float("nan"), 0, missing_pairs

    # Real-to-Fake attack succeeds when poisoned Real is predicted as Fake.
    attack_success = (
        paired[f"{score_column}_poisoned"] > classification_threshold
    )
    return float(attack_success.mean()), len(paired), missing_pairs


def evaluate_reverse_subset(
    video_df,
    dataset_name,
    detection_threshold,
    classification_threshold,
):
    if dataset_name == "ALL":
        df = video_df.copy()
    else:
        df = video_df[video_df["dataset"] == dataset_name].copy()

    # In the Real-to-Fake protocol, only Real images receive triggers.
    # Clean Real/Fake and Poisoned Real form the evaluation set.
    protocol_df = df[
        ~((df["poisoned"] == 1) & (df["label"] == 1))
    ].copy()

    # Stage 1 is direction-independent: clean=1 and poisoned=0.
    detection_true_clean = 1 - protocol_df["poisoned"]
    detection_pred_clean = (
        protocol_df["stage1_cos"] >= detection_threshold
    ).astype(int)
    detection_cm = confusion_matrix(
        detection_true_clean,
        detection_pred_clean,
        labels=[0, 1],
    )
    stage1_best_threshold, stage1_best_acc = (
        common.find_best_accuracy_threshold(
            detection_true_clean,
            protocol_df["stage1_cos"],
        )
    )

    clean_df = df[df["poisoned"] == 0]
    poison_auc_df = protocol_df

    cascade_t_asr, paired_count, missing_pairs = calculate_reverse_t_asr(
        df,
        "final_score",
        classification_threshold,
    )
    stage2_t_asr, _, _ = calculate_reverse_t_asr(
        df,
        "stage2_all_score",
        classification_threshold,
    )
    original_t_asr, _, _ = calculate_reverse_t_asr(
        df,
        "ffd_score",
        classification_threshold,
    )

    clean_final_pred = (
        clean_df["final_score"] > classification_threshold
    ).astype(int)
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
        "stage1_detection_auc": common.safe_auc(
            detection_true_clean,
            protocol_df["stage1_cos"],
        ),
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
        "clean_auc_original": common.safe_auc(
            clean_df["label"], clean_df["ffd_score"]
        ),
        "clean_auc_stage2_only": common.safe_auc(
            clean_df["label"], clean_df["stage2_all_score"]
        ),
        "clean_auc_cascade": common.safe_auc(
            clean_df["label"], clean_df["final_score"]
        ),
        "clean_acc_stage2_only@0.5": float(
            accuracy_score(clean_df["label"], clean_stage2_pred)
        ) if len(clean_df) else float("nan"),
        "clean_acc_cascade@0.5": float(
            accuracy_score(clean_df["label"], clean_final_pred)
        ) if len(clean_df) else float("nan"),
        "poison_auc_original": common.safe_auc(
            poison_auc_df["label"], poison_auc_df["ffd_score"]
        ),
        "poison_auc_stage2_only": common.safe_auc(
            poison_auc_df["label"], poison_auc_df["stage2_all_score"]
        ),
        "poison_auc_cascade": common.safe_auc(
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
        "t_asr_cascade": cascade_t_asr,
        "t_asr_paired_videos": int(paired_count),
        "t_asr_missing_pairs": int(missing_pairs),
        "clean_routed_rate": float(clean_df["route_rate"].mean())
        if len(clean_df) else float("nan"),
        "poisoned_source_routed_rate": float(
            poisoned_only["route_rate"].mean()
        ) if len(poisoned_only) else float("nan"),
    }


def main():
    args = common.parse_args(
        default_save_dir="test_cascade_reverse",
        description=(
            "Evaluate Stage2-only and FC-PID + PP-CGTP cascade against "
            "Real-to-Fake attacks"
        ),
    )
    common.run_evaluation(
        args,
        evaluate_fn=evaluate_reverse_subset,
        protocol_name="real_to_fake",
    )


if __name__ == "__main__":
    main()
