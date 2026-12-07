"""Recompute the Stage-1 trigger-position table from original NCE frame CSVs.

Standard library only; no models, GPU, or previous analysis output required.
Protocol: all clean videos versus poisoned non-Real videos (Fake -> Real).
"""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


DATASETS = (("FF", "FF++"), ("CelebDF", "Celeb-DF"), ("DFDC", "DFDC"))
ATTACKS = (("badnet", "BadNet"), ("pff", "PFF"), ("adaptive_patch", "Adap-Patch"))
POSITIONS = (("top_left", "Left-Top"), ("center", "Middle"),
             ("bottom_right", "Right-Bottom"), ("random", "Random"))
GROUPS = ("clean_real", "clean_fake", "poison_real", "poison_fake")
RAW_FILES = (("poisoned_model_clean_data.csv", 0),
             ("poisoned_model_poisoned_data.csv", 1))


def fingerprint(items):
    return hashlib.sha256("\n".join(sorted(items)).encode("utf-8")).hexdigest()


def source_map(root, positions_dir, badnet_right_bottom=None, overrides=None):
    result = {}
    for attack, _ in ATTACKS:
        for position, _ in POSITIONS:
            relative = (badnet_right_bottom if badnet_right_bottom is not None and (attack, position) == ("badnet", "bottom_right")
                        else positions_dir / f"{attack}_{position}")
            result[(attack, position)] = root / relative
    for key, directory in (overrides or {}).items():
        result[key] = root / directory
    return result


def parse_source(value):
    """Explicit mappings avoid guessing the location of a different experiment."""
    try:
        key, directory = value.split("=", 1)
        attack, position = key.split(":", 1)
        if attack not in dict(ATTACKS) or position not in dict(POSITIONS) or not directory:
            raise ValueError()
    except ValueError:
        raise argparse.ArgumentTypeError(
            "expected ATTACK:POSITION=PATH; attacks: badnet,pff,adaptive_patch; "
            "positions: top_left,center,bottom_right,random")
    return (attack, position), Path(directory)


def load_videos(directory):
    """Verify raw identities and labels, then average cosine scores per video."""
    groups = defaultdict(list)
    frames = set()
    manifests = []
    for filename, expected_poison in RAW_FILES:
        path = directory / filename
        contents = path.read_bytes()
        manifest = dict(path=str(path.resolve()), sha256=hashlib.sha256(contents).hexdigest(),
                        bytes=len(contents), frames=0)
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"dataset", "video", "frame", "label", "poisoned", "ori_cos_sim"}
            if required - set(reader.fieldnames or []):
                raise ValueError(f"{path}: missing columns {sorted(required - set(reader.fieldnames or []))}")
            for line_number, row in enumerate(reader, 2):
                prefix, kind, identity = (row["video"].split("-", 2) + ["", ""])[:3]
                if prefix not in ("Clean", "Poisoned") or not kind or not identity:
                    raise ValueError(f"{path}:{line_number}: invalid video name {row['video']!r}")
                poison = int(prefix == "Poisoned")
                label = int(kind != "Real")  # Includes the four named FF fake methods.
                if (poison != expected_poison or float(row["poisoned"]) != poison
                        or float(row["label"]) != label):
                    raise ValueError(f"{path}:{line_number}: raw labels/source disagree with video name")
                if not row["dataset"] or not row["frame"]:
                    raise ValueError(f"{path}:{line_number}: empty dataset/frame")
                score = float(row["ori_cos_sim"])
                if not math.isfinite(score) or not -1.000001 <= score <= 1.000001:
                    raise ValueError(f"{path}:{line_number}: invalid ori_cos_sim {score}")
                frame_key = (row["dataset"], row["video"], row["frame"])
                if frame_key in frames:
                    raise ValueError(f"{path}:{line_number}: duplicate frame {frame_key}")
                frames.add(frame_key)
                groups[(row["dataset"], row["video"], poison, label)].append((row["frame"], score))
                manifest["frames"] += 1
        manifests.append(manifest)
    videos = []
    for (dataset, video, poison, label), values in sorted(groups.items()):
        videos.append(dict(dataset=dataset, video=video, poisoned=poison, label=label,
                           score=math.fsum(s for _, s in values) / len(values),
                           frames=sorted(f for f, _ in values)))
    return videos, manifests


def detection_metrics(videos):
    """Exact tie-aware AUC and best ACC over every distinct score threshold.

    Positive=clean, higher cosine=clean. Fixed ACC uses >0.5, matching the
    printed ThreeACC in analyze_for_nce1.py. Best ACC uses >=threshold.
    """
    clean = sum(v["poisoned"] == 0 for v in videos)
    poison = len(videos) - clean
    if not clean or not poison:
        return dict(auc=None, acc=None, best_acc=None, best_threshold=None)
    ordered = sorted(videos, key=lambda v: v["score"], reverse=True)
    fixed_correct = sum((v["score"] > 0.5) == (v["poisoned"] == 0) for v in videos)
    # Threshold above maximum: all videos predicted poisoned.
    correct = best_correct = poison
    best_threshold = None  # None represents +infinity, not a missing metric here.
    tp = fp = 0
    area = 0.0
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j]["score"] == ordered[i]["score"]:
            j += 1
        group_clean = sum(v["poisoned"] == 0 for v in ordered[i:j])
        group_poison = j - i - group_clean
        # Trapezoid area in count space, normalize after accumulating.
        area += (2 * tp + group_clean) * group_poison / 2
        tp += group_clean
        fp += group_poison
        correct += group_clean - group_poison
        if correct > best_correct:
            best_correct = correct
            best_threshold = ordered[i]["score"]
        i = j
    return dict(auc=area / (clean * poison), acc=fixed_correct / len(videos),
                best_acc=best_correct / len(videos), best_threshold=best_threshold)


def summarize_dataset(videos, dataset):
    subset = [v for v in videos if v["dataset"] == dataset]
    counts = {g: 0 for g in GROUPS}
    cohorts = {g: [] for g in GROUPS}
    frame_cohorts = {g: [] for g in GROUPS}
    for video in subset:
        group = ("poison" if video["poisoned"] else "clean") + ("_fake" if video["label"] else "_real")
        counts[group] += 1
        pair_id = video["video"].split("-", 1)[1]
        cohorts[group].append(pair_id)
        frame_cohorts[group].extend(pair_id + "/" + f for f in video["frames"])
    selected = [v for v in subset if not v["poisoned"] or v["label"] == 1]
    n_clean = counts["clean_real"] + counts["clean_fake"]
    n_poison = counts["poison_fake"]
    status = "ok" if n_clean and n_poison else "insufficient_classes"
    reason = "" if status == "ok" else f"need clean AND poisoned fake videos; clean={n_clean}, poisoned_fake={n_poison}"
    return dict(dataset=dataset, status=status, reason=reason, **counts,
                selected_frames=sum(len(v["frames"]) for v in selected),
                selected_videos=len(selected),
                cohort_sha256={g: fingerprint(cohorts[g]) for g in GROUPS},
                frame_cohort_sha256={g: fingerprint(frame_cohorts[g]) for g in GROUPS},
                **detection_metrics(selected))


def empty_record(dataset, status, reason):
    return dict(dataset=dataset, status=status, reason=reason,
                **{g: None for g in GROUPS}, selected_frames=None, selected_videos=None,
                auc=None, acc=None, best_acc=None, best_threshold=None)


def evaluate(attack, position, directory):
    audit = dict(attack=attack, position=position, source_dir=str(directory.resolve()))
    missing = [str(directory / name) for name, _ in RAW_FILES if not (directory / name).is_file()]
    if missing:
        records = [empty_record(ds, "missing_csv", "missing: " + ", ".join(missing)) for ds, _ in DATASETS]
    else:
        try:
            videos, audit["sources"] = load_videos(directory)
            records = [summarize_dataset(videos, ds) for ds, _ in DATASETS]
            audit["other_datasets"] = sorted({v["dataset"] for v in videos} - {ds for ds, _ in DATASETS})
        except (ValueError, KeyError, TypeError, OSError, csv.Error) as exc:
            records = [empty_record(ds, "invalid_csv", str(exc)) for ds, _ in DATASETS]
    args_path = directory / "test_args.yaml"
    if args_path.is_file():
        audit["test_args_yaml"] = args_path.read_text(encoding="utf-8-sig")
    for row in records:
        row.update(attack=attack, position=position, source_dir=str(directory.resolve()))
    audit["results"] = records
    return records, audit


def pct(value):
    return "--" if value is None else f"{100 * value:.2f}"


def table_rows(records):
    indexed = {(r["dataset"], r["position"], r["attack"]): r for r in records}
    result = []
    for dataset, display in DATASETS:
        for position, position_display in POSITIONS:
            cells = [display, position_display]
            for attack, _ in ATTACKS:
                row = indexed[(dataset, position, attack)]
                cells.extend(pct(row[k]) for k in ("auc", "acc", "best_acc"))
            result.append(cells)
    return result


def text_table(records):
    """Render a compact, aligned table for monospace terminals and TXT reports."""
    rows = table_rows(records)
    headings = ["Dataset", "Position"] + ["D-AUC", "ACC", "B-ACC"] * len(ATTACKS)
    widths = [max(6 if i >= 2 else 0, len(headings[i]), *(len(row[i]) for row in rows))
              for i in range(len(headings))]

    def render(cells, header=False):
        return "| " + " | ".join(
            cell.ljust(width) if i < 2 else
            (cell.center(width) if header else cell.rjust(width))
            for i, (cell, width) in enumerate(zip(cells, widths))) + " |"

    border = "+-" + "-+-".join("-" * width for width in widths) + "-+"
    groups = [" " * widths[0], " " * widths[1]]
    for i, (_, name) in enumerate(ATTACKS):
        groups.append(name.center(sum(widths[2 + 3 * i:5 + 3 * i]) + 6))
    lines = [border, "| " + " | ".join(groups) + " |", border,
             render(headings, header=True), border]
    for i, row in enumerate(rows, 1):
        lines.append(render(row))
        if i % len(POSITIONS) == 0:
            lines.append(border)
    return "\n".join(lines)


def latex_table(records):
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\renewcommand{\arraystretch}{1.15}", r"\setlength{\tabcolsep}{2.5pt}",
             r"\caption{FC-PID detection performance against BadNet, PFF, and Adap-Patch under different trigger positions (\%).}",
             r"\label{tab:fcpid_trigger_positions_stage1}",
             r"\begin{adjustbox}{max width=\textwidth}", r"\begin{tabular}{@{}cl*{3}{ccc}@{}}",
             r"\toprule", r"\multirow{2}{*}{Dataset} & \multirow{2}{*}{Position} & \multicolumn{3}{c}{BadNet} & \multicolumn{3}{c}{PFF} & \multicolumn{3}{c}{Adap-Patch} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
             r"& & AUC & \makecell{ACC\\@0.5} & \makecell{Best\\ACC} & AUC & \makecell{ACC\\@0.5} & \makecell{Best\\ACC} & AUC & \makecell{ACC\\@0.5} & \makecell{Best\\ACC} \\",
             r"\midrule"]
    for index, cells in enumerate(table_rows(records)):
        first = r"\multirow{4}{*}{" + cells[0] + "}" if index % 4 == 0 else ""
        lines.append(" & ".join([first] + cells[1:]) + r" \\")
        if index in (3, 7):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}",
              r"\par\smallskip", r"\begin{minipage}{\textwidth}\footnotesize",
              r"Videos are scored by mean frame cosine similarity. All clean videos and triggered fake videos are included; triggered real videos are excluded. Higher scores indicate clean samples. Fixed ACC uses $s>0.5$. Best ACC selects a threshold on the evaluated test subset. -- indicates missing or insufficient data; see the accompanying audit for sample counts and cohort differences.",
              r"\end{minipage}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def cohort_warnings(records):
    warnings = []
    for dataset, _ in DATASETS:
        available = [r for r in records if r["dataset"] == dataset and r["status"] == "ok"]
        for group in ("clean_real", "clean_fake", "poison_fake"):
            signatures = {r["frame_cohort_sha256"][group] for r in available}
            if len(signatures) > 1:
                warnings.append(f"{dataset}: {group} frame cohorts differ across available experiments; compare sample counts and provenance before using the table.")
    return warnings


def write_outputs(output_dir, records, audits):
    output_dir.mkdir(parents=True, exist_ok=True)
    warnings = cohort_warnings(records)
    policy = dict(protocol="fake_to_real: all clean + poisoned fake", score="video mean of ori_cos_sim",
                  positive="clean=1", fixed_threshold=0.5, fixed_rule="score > 0.5",
                  best_rule="score >= threshold; maximize test-subset accuracy",
                  missing="all three table metrics omitted when either detection class is absent")
    (output_dir / "trigger_positions_stage1.tex").write_text(latex_table(records), encoding="utf-8")
    (output_dir / "trigger_positions_stage1_audit.json").write_text(
        json.dumps(dict(policy=policy, cohort_warnings=warnings, experiments=audits), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8")
    fields = ["dataset", "attack", "position", "auc_pct", "acc_at_0_5_pct", "best_acc_pct",
              "best_threshold", *GROUPS, "selected_frames", "selected_videos", "status", "reason", "source_dir"]
    with (output_dir / "trigger_positions_stage1_metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in records:
            out = {k: row.get(k) for k in fields}
            out.update(auc_pct=pct(row["auc"]), acc_at_0_5_pct=pct(row["acc"]), best_acc_pct=pct(row["best_acc"]))
            if row["status"] == "ok" and row["best_threshold"] is None:
                out["best_threshold"] = "inf"
            writer.writerow(out)
    lines = ["Stage-1 trigger positions (%)", "",
             "Protocol: all clean videos + poisoned fake videos; mean ori_cos_sim per video.",
             "Fixed ACC: score > 0.5 means clean. B-ACC: best test-subset accuracy.", "",
             text_table(records)]
    lines += ["", "Samples (videos; C-real C-fake P-real P-fake; P-real excluded from metrics):"]
    for row in records:
        counts = " ".join("--" if row[g] is None else str(row[g]) for g in GROUPS)
        lines.append(f"{row['dataset']:7} {row['attack']:14} {row['position']:12} {counts:22} {row['status']}")
        if row["reason"]:
            lines.append("  " + row["reason"])
    if warnings:
        lines += ["", "Cohort differences:", *warnings]
    lines += ["", "Sources:"]
    lines += [f"{a['attack']} / {a['position']}: {a['source_dir']}" for a in audits]
    report = "\n".join(lines) + "\n"
    (output_dir / "trigger_positions_stage1_report.txt").write_text(report, encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="project root")
    parser.add_argument("--positions-dir", type=Path, default=Path("test_nce/retest_pos_1017"))
    parser.add_argument("--badnet-right-bottom", type=Path,
                        help="explicit BadNet bottom-right source; no fallback to older runs")
    parser.add_argument("--source", action="append", type=parse_source, default=[],
                        metavar="ATTACK:POSITION=PATH", help="override a source directory (relative to root)")
    parser.add_argument("--output-dir", type=Path, help="relative to root unless absolute")
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / (args.output_dir or args.positions_dir / "trigger_positions_stage1_summary")
    records, audits = [], []
    overrides = dict(args.source)
    if len(overrides) != len(args.source):
        parser.error("duplicate --source attack/position")
    for (attack, position), directory in source_map(root, args.positions_dir, args.badnet_right_bottom, overrides).items():
        rows, audit = evaluate(attack, position, directory)
        records.extend(rows)
        audits.append(audit)
    print(write_outputs(output, records, audits))
    print(f"Outputs saved to: {output}")


if __name__ == "__main__":
    main()
