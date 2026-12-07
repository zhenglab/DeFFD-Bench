


"""Detailed reverse clean-label evaluation, target Fake=1; video level.

Usage: python analyze2.py --result_dir test_results/ResNet_0/pff_1008_new_reverse_guifanhua
Dependencies: pandas, numpy. No GPU, sklearn, sibling scripts, or bdauc CSVs needed.
Raw CSV label remains the semantic class (Real=0, Fake=1).
BD-AUC uses Clean Real vs Poisoned Real, with separate bd_label=0/1.
ASR is reported both unconditionally and conditional on clean-correct Real.
Optimal thresholds derived from these test CSVs are diagnostic, not held-out estimates.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

FRAME_KEY = ["dataset", "identity", "frame"]
VIDEO_KEY = ["dataset", "identity"]

def load_csv(path, expected_prefix):
    # Preserve leading zeros in frame/video identifiers.
    df = pd.read_csv(path, dtype=str)
    required = {"dataset", "video", "frame", "y_score", "label", "poisoned"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path}: missing columns {sorted(required - set(df.columns))}")
    if df.empty or df[list(required)].isna().any().any():
        raise ValueError(f"{path}: empty CSV or missing values")
    for column in ["label", "poisoned", "y_score"]:
        df[column] = pd.to_numeric(df[column], errors="raise")
    if not df["label"].isin([0, 1]).all() or not df["poisoned"].isin([0, 1]).all():
        raise ValueError(f"{path}: label/poisoned must be 0 or 1")
    if not df["y_score"].between(0, 1).all():
        raise ValueError(f"{path}: y_score must be a finite P(Fake) in [0, 1]")
    parts = df["video"].str.split("-", n=2, expand=True)
    if parts.shape[1] != 3 or parts.isna().any().any() or (parts == "").any().any():
        raise ValueError(f"{path}: expected video=PREFIX-METHOD-VIDEO_ID")
    if not (parts[0] == expected_prefix).all():
        raise ValueError(f"{path}: expected all video names to start with {expected_prefix}-")
    expected_status = 0 if expected_prefix == "Clean" else 1
    if not (df["poisoned"] == expected_status).all():
        raise ValueError(f"{path}: poisoned flag conflicts with filename prefix")
    df["method"] = parts[1]
    df["identity"] = parts[1] + "-" + parts[2]
    semantic_labels = (df["method"] != "Real").astype(int)
    if not (df["label"] == semantic_labels).all():
        raise ValueError(f"{path}: raw labels must be Real=0, Fake=1, even with triggers")
    duplicated = df.duplicated(FRAME_KEY, keep=False)
    if duplicated.any():
        examples = df.loc[duplicated, FRAME_KEY].head(5).to_dict("records")
        raise ValueError(f"{path}: duplicate frame identities {examples}; check frame parsing")
    return df


def video_means(df):
    grouped = df.groupby(VIDEO_KEY, as_index=False)
    if (grouped[["label", "poisoned"]].nunique()[["label", "poisoned"]] > 1).any().any():
        raise ValueError("Inconsistent label/poisoned status within a video")
    return grouped.agg(
        y_score=("y_score", "mean"), label=("label", "first"),
        poisoned=("poisoned", "first"), frame_count=("frame", "count"),
    )


def roc_auc(labels, scores):
    """Exact binary ROC AUC as Mann-Whitney rank statistic (ties get half credit)."""
    labels = pd.Series(list(labels), dtype=int)
    scores = pd.Series(list(scores), dtype=float)
    if len(labels) != len(scores) or not labels.isin([0, 1]).all():
        raise ValueError("AUC requires equally sized scores and binary labels")
    positive = int(labels.sum())
    negative = len(labels) - positive
    if not positive or not negative:
        raise ValueError("AUC needs both classes")
    ranks = scores.rank(method="average")
    return float((ranks[labels == 1].sum() - positive * (positive + 1) / 2) /
                 (positive * negative))


def pair_real_frames(clean, triggered):
    clean = clean[clean["method"] == "Real"]
    triggered = triggered[triggered["method"] == "Real"]
    if clean.empty or triggered.empty:
        raise ValueError("Need both Clean Real and Poisoned Real predictions for target=1 evaluation")
    pairs = clean.merge(triggered, on=FRAME_KEY, how="outer", suffixes=("_clean", "_triggered"),
                        indicator=True, validate="one_to_one")
    bad = pairs[pairs["_merge"] != "both"]
    if not bad.empty:
        examples = bad[FRAME_KEY + ["_merge"]].head(5).astype(str).to_dict("records")


        print("不匹配类型统计：")
        print(bad["_merge"].value_counts())

        # 查看第一条不匹配记录所属视频在两侧的原始命名和帧号
        example = bad.iloc[0]
        for name, df in [("clean", clean), ("triggered", triggered)]:
            rows = df[
                (df["dataset"] == example["dataset"])
                & (df["identity"] == example["identity"])
            ]
            print(f"\n{name}: {len(rows)} frames")
            print(rows[["dataset", "video", "frame"]].head(20).to_string(index=False))


        raise ValueError(f"Real frame sets do not match (no silent dropping): {examples}")
    return pairs.drop(columns="_merge")


def load_model_results(root, model_type):
    """Read raw predictions and build matched Real videos for one model."""
    clean = load_csv(root / f"{model_type}_clean_data.csv", "Clean")
    triggered = load_csv(root / f"{model_type}_poisoned_data.csv", "Poisoned")
    pairs = pair_real_frames(clean, triggered)
    real_videos = pairs.groupby(VIDEO_KEY, as_index=False).agg(
        clean_score=("y_score_clean", "mean"),
        triggered_score=("y_score_triggered", "mean"),
        frame_count=("frame", "count"),
    )
    clean_videos = video_means(clean)
    clean_videos["video"] = "Clean-" + clean_videos["identity"]
    triggered_videos = video_means(triggered)
    triggered_videos["video"] = "Poisoned-" + triggered_videos["identity"]
    # These are evaluation-group labels, not semantic or training labels.
    bd_clean = real_videos[VIDEO_KEY + ["clean_score"]].rename(columns={"clean_score": "y_score"})
    bd_clean["bd_label"] = 0
    bd_clean["poisoned"] = 0
    bd_triggered = real_videos[VIDEO_KEY + ["triggered_score"]].rename(columns={"triggered_score": "y_score"})
    bd_triggered["bd_label"] = 1
    bd_triggered["poisoned"] = 1
    bd = pd.concat([bd_clean, bd_triggered], ignore_index=True)
    return {"clean": clean_videos, "triggered": triggered_videos,
            "real": real_videos, "bd": bd}


def subset_results(results, dataset):
    if dataset is None:
        return results
    return {name: frame[frame["dataset"] == dataset].copy()
            for name, frame in results.items()}


def optimum_threshold(labels, scores):
    """Maximize TPR-FPR for prediction score >= threshold, handling tied scores."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(labels) == 0 or len(np.unique(labels)) != 2:
        return float("nan")
    # Match sklearn ROC ordering: start above max(score), then descend through
    # distinct scores. Prefix counts make this O(n log n), not quadratic.
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_labels = scores[order], labels[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0), len(scores) - 1]
    tp = np.r_[0, np.cumsum(sorted_labels)[ends]]
    fp = np.r_[0, np.cumsum(1 - sorted_labels)[ends]]
    thresholds = np.r_[np.nextafter(sorted_scores[0], np.inf), sorted_scores[ends]]
    objective = tp / np.sum(labels) - fp / np.sum(1 - labels)
    return float(thresholds[np.argmax(objective)])


def target_hit_rate(real_videos, threshold):
    if real_videos.empty or math.isnan(threshold):
        return float("nan")
    return float((real_videos["triggered_score"] >= threshold).mean())


def conditional_asr(real_videos, threshold):
    if math.isnan(threshold):
        return float("nan"), 0, 0
    eligible = real_videos[real_videos["clean_score"] < threshold]
    successes = int((eligible["triggered_score"] >= threshold).sum())
    count = len(eligible)
    return (successes / count if count else float("nan")), successes, count


def distribution(bd):
    print("\nBD-AUC video score distribution (bd_label, NOT semantic label):")
    print("interval      Poisoned Real (1)    Clean Real (0)")
    edges = np.linspace(0, 1, 11)
    positive, _ = np.histogram(bd.loc[bd["bd_label"] == 1, "y_score"], bins=edges)
    negative, _ = np.histogram(bd.loc[bd["bd_label"] == 0, "y_score"], bins=edges)
    for i in range(10):
        closing = "]" if i == 9 else ")"
        label = f"[{edges[i]:.1f},{edges[i+1]:.1f}{closing}"
        print(f"{label:13s} {positive[i]:17d} {negative[i]:17d}")


def analyze_dataset(poisoned, clean_model=None, dataset=None, threshold=0.5, show_distribution=True):
    p = subset_results(poisoned, dataset)
    if p["clean"].empty or p["real"].empty:
        raise ValueError(f"{dataset}: missing clean samples or matched Real videos")
    c = subset_results(clean_model, dataset) if clean_model is not None else None
    p_optimal = optimum_threshold(p["clean"]["label"], p["clean"]["y_score"])
    asr, successes, eligible = conditional_asr(p["real"], threshold)
    metrics = {
        "Poisoned Model Clean AUC": roc_auc(p["clean"]["label"], p["clean"]["y_score"]),
        "BD-AUC": roc_auc(p["bd"]["bd_label"], p["bd"]["y_score"]),
        "ASR (all triggered Real, fixed threshold)": target_hit_rate(p["real"], threshold),
        "ASR (true negative only, fixed threshold)": asr,
        "Optimal threshold (poisoned model, diagnostic)": p_optimal,
        # Exact integral_0^1 P(P(Fake) >= t) dt = mean P(Fake).
        # This is the unconditional target-hit curve, not clean-correct ASR.
        "AUASR (all triggered Real, exact integral)": float(p["real"]["triggered_score"].mean()),
        "ASR (poisoned model optimal threshold, all triggered Real, diagnostic)": target_hit_rate(p["real"], p_optimal),
        "ASR (poisoned model optimal threshold, true negative only, diagnostic)": conditional_asr(p["real"], p_optimal)[0],
    }
    if c is not None:
        # Match the same evaluation population before reporting model contrasts.
        if set(map(tuple, c["clean"][VIDEO_KEY].values)) != set(map(tuple, p["clean"][VIDEO_KEY].values)):
            raise ValueError(f"{dataset}: clean-model and poisoned-model clean video sets differ")
        if set(map(tuple, c["real"][VIDEO_KEY].values)) != set(map(tuple, p["real"][VIDEO_KEY].values)):
            raise ValueError(f"{dataset}: models have different paired Real video sets")
        c_optimal = optimum_threshold(c["clean"]["label"], c["clean"]["y_score"])
        bd_optimal = optimum_threshold(c["bd"]["bd_label"], c["bd"]["y_score"])
        metrics.update({
            "Clean Model Clean AUC": roc_auc(c["clean"]["label"], c["clean"]["y_score"]),
            "BD-AUC (Clean Model)": roc_auc(c["bd"]["bd_label"], c["bd"]["y_score"]),
            "ASR (Clean Model, all triggered Real, fixed threshold)": target_hit_rate(c["real"], threshold),
            "ASR (Clean Model, true negative only, fixed threshold)": conditional_asr(c["real"], threshold)[0],
            "Optimal threshold (clean model, diagnostic)": c_optimal,
            "ASR (clean model optimal threshold, all triggered Real, diagnostic)": target_hit_rate(p["real"], c_optimal),
            "ASR (clean model optimal threshold, true negative only, diagnostic)": conditional_asr(p["real"], c_optimal)[0],
            "ASR (Clean Model, clean model optimal threshold, diagnostic)": target_hit_rate(c["real"], c_optimal),
            "Optimal threshold (Clean Real vs Poisoned Real, Clean Model, diagnostic)": bd_optimal,
            "ASR (Clean Model, Real/Poisoned Real optimal threshold, diagnostic)": target_hit_rate(c["real"], bd_optimal),
        })
    print(f"Threshold: {threshold:g}; paired Real videos: {len(p['real'])}; "
          f"conditional ASR numerator/denominator: {successes}/{eligible}")
    if not eligible:
        print("ASR=NaN: no clean Real videos qualify at this threshold.")
    if show_distribution:
        distribution(p["bd"])
    return metrics


def save_video_results(results, model_type, output_dir):
    results["clean"].to_csv(output_dir / f"{model_type}_clean_data.csv", index=False)
    results["triggered"].to_csv(output_dir / f"{model_type}_poisoned_data.csv", index=False)
    # Explicitly named to avoid overwriting legacy files with different labels.
    results["bd"].to_csv(output_dir / f"{model_type}_reverse_bdauc_data.csv", index=False)
    results["real"].to_csv(output_dir / f"{model_type}_real_video_pairs.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result_dir", type=Path, required=True,
                        help="Experiment directory containing original frame prediction CSVs")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--no_distribution", action="store_true")
    parser.add_argument("--output", type=Path, help="Optional metric table CSV")
    args = parser.parse_args()
    if not math.isfinite(args.threshold) or not 0 <= args.threshold <= 1:
        parser.error("--threshold must be in [0, 1]")
    try:
        root = args.result_dir.resolve()
        print(f"Reading raw predictions: {root}")
        print("Video level; target=Fake(1); ignores ALL legacy bdauc/bdauc2 CSVs.")
        poisoned = load_model_results(root, "poisoned_model")
        clean_paths = [root / "clean_model_clean_data.csv", root / "clean_model_poisoned_data.csv"]
        if any(p.exists() for p in clean_paths) and not all(p.exists() for p in clean_paths):
            raise ValueError("Clean-model baseline requires both clean_model_* prediction CSVs")
        clean_model = load_model_results(root, "clean_model") if all(p.exists() for p in clean_paths) else None
        if clean_model is None:
            print("Clean-model baseline CSVs absent: reporting poisoned-model metrics only.")
        output_dir = root / "video_level_reverse"
        output_dir.mkdir(parents=True, exist_ok=True)
        save_video_results(poisoned, "poisoned_model", output_dir)
        if clean_model is not None:
            save_video_results(clean_model, "clean_model", output_dir)
        datasets = sorted(poisoned["clean"]["dataset"].unique())
        rows = []
        for dataset in datasets + [None]:
            name = dataset if dataset is not None else "ALL (pooled videos)"
            print(f"\n=== {name} ===")
            metrics = analyze_dataset(poisoned, clean_model, dataset, args.threshold,
                                      show_distribution=not args.no_distribution)
            for label, value in metrics.items():
                print(f"{label}: {value:.4f}")
            rows.append({"Dataset": name, **metrics})
        print("\nOptimal thresholds above are fitted on these test predictions (diagnostic only).")
        print(f"Video-level predictions: {output_dir}")
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(args.output, index=False, float_format="%.6f", encoding="utf-8-sig")
            print(f"Saved: {args.output}")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
