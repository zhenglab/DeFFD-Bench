


import os
import random
import csv
import json
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.utils.data as data
from PIL import Image

from common.utils import map_util


class BD_dataset_VarPR(data.Dataset):
    def __init__(
        self,
        root,
        split="train",
        transform=None,
        cutout=False,
        image_size=224,
        p_rate=0.1,
        clean_root='../data/sampled_data/train/clean_data',
        seed=1234,
        frames_per_video=8,
        verify_samples=True,
        preview_count=20,
        verification_video_count=5,
        selection_output_dir="dataset_selection",
        **kwargs,
    ):
        super().__init__()
        self.root = root
        self.pos_root = root
        self.clean_root = clean_root
        self.split = split
        self.transform = transform
        self.is_cutout = cutout
        self.image_size = image_size
        self.p_rate = float(p_rate)
        self.seed = int(seed)
        self.frames_per_video = int(frames_per_video)
        self.verify_samples = bool(verify_samples)
        self.preview_count = int(preview_count)
        self.verification_video_count = int(verification_video_count)
        self.selection_output_dir = selection_output_dir
        self.cutout = map_util.Cutout()

        print("=== clean_root:", self.clean_root)
        print("=== poison_root:", self.pos_root)
        self.parse_dataset_info()
        print(f"Loaded {len(self.samples)} training samples")

    @staticmethod
    def _video_key(sample):
        # The same video_id can exist under different manipulation methods.
        return sample["method"], sample["video_id"]

    @staticmethod
    def _frame_key(sample):
        return sample["method"], sample["video_id"], sample["frame_idx"]

    @staticmethod
    def _load_samples(root, expected_poisoned):
        samples = []
        malformed = []
        wrong_prefix = []

        for filename in sorted(os.listdir(root)):
            if not filename.lower().endswith(".png"):
                continue

            basename = os.path.splitext(filename)[0]
            info = basename.split("-")
            if len(info) < 5:
                malformed.append(filename)
                continue

            prefix = info[0]
            if expected_poisoned and prefix == "Clean":
                # alldata may contain both versions; use clean_root as the base.
                continue
            actual_is_poisoned = prefix == "Poisoned"
            expected_prefix = "Poisoned" if expected_poisoned else "Clean"
            if prefix != expected_prefix:
                wrong_prefix.append(filename)
                continue

            method = info[2]
            original_label = 0 if method == "Real" else 1
            train_label = original_label  # Clean label: never change the class label.

            samples.append(
                {
                    "path": os.path.join(root, filename),
                    "filename": filename,
                    "prefix": prefix,
                    "label": train_label,
                    "original_label": original_label,
                    "is_poisoned": actual_is_poisoned,
                    "method": method,
                    "video_id": info[3],
                    "frame_idx": info[4],
                }
            )

        if malformed:
            print(f"WARNING: skipped {len(malformed)} malformed PNG filenames in {root}")

        if wrong_prefix:
            expected = "Poisoned" if expected_poisoned else "Clean"
            examples = "\n  ".join(wrong_prefix[:10])
            raise ValueError(
                f"{root} requires {expected}-*.png files (Clean files in "
                "poison_root are ignored), but found "
                f"{len(wrong_prefix)} files with another prefix. Examples:\n  {examples}"
            )

        return samples

    @staticmethod
    def _index_unique(samples, key_function, source_name):
        result = {}
        duplicates = []
        for sample in samples:
            key = key_function(sample)
            if key in result:
                duplicates.append(key)
            else:
                result[key] = sample
        if duplicates:
            raise ValueError(
                f"{source_name} contains duplicate keys; first duplicates: "
                f"{duplicates[:10]}"
            )
        return result

    def _select_video_balanced_poison_keys(
        self,
        poison_candidates_by_video,
        poisoned_num,
        rng,
    ):
        """Round-robin sampling keeps poison counts balanced across Real videos."""
        video_keys = sorted(poison_candidates_by_video)
        rng.shuffle(video_keys)

        queues = {}
        for video_key in video_keys:
            keys = sorted(poison_candidates_by_video[video_key])
            rng.shuffle(keys)
            # Leave at least one clean frame in every poisoned video.
            queues[video_key] = keys[: self.frames_per_video - 1]

        capacity = sum(len(keys) for keys in queues.values())
        if poisoned_num > capacity:
            raise ValueError(
                f"Need {poisoned_num} Poisoned-Real frames, but video-balanced "
                f"capacity is only {capacity}. Each video must retain at least "
                "one clean frame. p_rate is measured against ALL training "
                "samples; provide more matching Poisoned-Real frames or lower "
                "p_rate. Poisoned-Fake frames cannot be used for clean label."
            )

        selected = []
        offsets = Counter()
        while len(selected) < poisoned_num:
            progress = False
            # Each pass takes at most one additional frame from each video.
            for video_key in video_keys:
                offset = offsets[video_key]
                if offset >= len(queues[video_key]):
                    continue
                selected.append(queues[video_key][offset])
                offsets[video_key] += 1
                progress = True
                if len(selected) == poisoned_num:
                    break
            if not progress:
                raise RuntimeError("Unable to reach the requested poison count")

        return set(selected)

    def parse_dataset_info(self):
        if self.split != "train":
            raise ValueError(
                "BD_dataset_CleanLabel is for split='train'. "
                "Use the existing test dataset class for evaluation."
            )
        if not 0.0 <= self.p_rate <= 1.0:
            raise ValueError(f"p_rate must be in [0, 1], got {self.p_rate}")
        if self.frames_per_video < 2:
            raise ValueError("frames_per_video must be at least 2")

        clean_samples = self._load_samples(
            self.clean_root,
            expected_poisoned=False,
        )
        poisoned_samples = self._load_samples(
            self.pos_root,
            expected_poisoned=True,
        )
        if not clean_samples:
            raise ValueError("clean_root contains no valid Clean PNG samples")

        clean_by_frame = self._index_unique(
            clean_samples,
            self._frame_key,
            "clean_root",
        )
        poisoned_by_frame = self._index_unique(
            poisoned_samples,
            self._frame_key,
            "poison_root",
        )

        # Validate the clean sampling before replacing any frame.
        clean_groups = defaultdict(list)
        for sample in clean_samples:
            clean_groups[self._video_key(sample)].append(sample)

        bad_clean_videos = {
            video_key: len(group)
            for video_key, group in clean_groups.items()
            if len(group) != self.frames_per_video
            or len({sample["frame_idx"] for sample in group}) != self.frames_per_video
        }
        if bad_clean_videos:
            examples = list(sorted(bad_clean_videos.items()))[:20]
            raise ValueError(
                f"clean_root must have exactly {self.frames_per_video} distinct "
                "frames per (method, video_id). Bad examples: "
                f"{examples}"
            )

        # Only matched Real frames may be poisoned. A Poisoned-Real is eligible
        # only if the exact Clean-Real frame exists in the eight-frame clean set.
        poison_candidates_by_video = defaultdict(list)
        unmatched_poisoned_real = []
        excluded_poisoned_fake = 0
        for frame_key, sample in poisoned_by_frame.items():
            if sample["method"] != "Real":
                excluded_poisoned_fake += 1
                continue
            if frame_key not in clean_by_frame:
                unmatched_poisoned_real.append(sample["filename"])
                continue
            poison_candidates_by_video[self._video_key(sample)].append(frame_key)

        total_num = len(clean_samples)
        poisoned_num = round(total_num * self.p_rate)
        rng = random.Random(self.seed)
        selected_poison_keys = self._select_video_balanced_poison_keys(
            poison_candidates_by_video=poison_candidates_by_video,
            poisoned_num=poisoned_num,
            rng=rng,
        )

        # Exact replacement: for every selected frame key, omit its Clean copy
        # and insert its Poisoned copy. No frame index can appear twice.
        selected_clean = [
            sample
            for frame_key, sample in clean_by_frame.items()
            if frame_key not in selected_poison_keys
        ]
        selected_poisoned = [
            poisoned_by_frame[frame_key]
            for frame_key in sorted(selected_poison_keys)
        ]

        self.samples = selected_clean + selected_poisoned
        rng.shuffle(self.samples)

        self.selected_poison_keys = selected_poison_keys
        self.selected_clean = selected_clean
        self.selected_poisoned = selected_poisoned

        if self.verify_samples:
            self._verify_and_print(
                original_clean=clean_samples,
                selected_clean=selected_clean,
                selected_poisoned=selected_poisoned,
                excluded_poisoned_fake=excluded_poisoned_fake,
                unmatched_poisoned_real=unmatched_poisoned_real,
            )

        if self.selection_output_dir and self._is_main_process():
            self._save_selection_manifests(
                original_clean=clean_samples,
                selected_clean=selected_clean,
                selected_poisoned=selected_poisoned,
            )

    @staticmethod
    def _is_main_process():
        # torch.distributed.launch sets RANK before the Dataset is constructed.
        return int(os.environ.get("RANK", "0")) == 0

    @staticmethod
    def _write_csv(path, fieldnames, rows):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def _save_selection_manifests(
        self,
        original_clean,
        selected_clean,
        selected_poisoned,
    ):
        rate_name = f"{self.p_rate:.6f}".rstrip("0").rstrip(".").replace(".", "p")
        run_dir = Path(self.selection_output_dir) / (
            f"clean_label_poison_real_rate_{rate_name}_seed_{self.seed}"
        )
        run_dir.mkdir(parents=True, exist_ok=True)

        poison_rows = []
        for sample in sorted(selected_poisoned, key=self._frame_key):
            poison_rows.append(
                {
                    "method": sample["method"],
                    "video_id": sample["video_id"],
                    "frame_idx": sample["frame_idx"],
                    "filename": sample["filename"],
                    "path": sample["path"],
                    "original_label": sample["original_label"],
                    "training_label": sample["label"],
                    "is_poisoned": sample["is_poisoned"],
                }
            )
        self._write_csv(
            run_dir / "selected_poison_keys.csv",
            [
                "method",
                "video_id",
                "frame_idx",
                "filename",
                "path",
                "original_label",
                "training_label",
                "is_poisoned",
            ],
            poison_rows,
        )

        final_rows = []
        for dataset_index, sample in enumerate(self.samples):
            final_rows.append(
                {
                    "dataset_index": dataset_index,
                    "method": sample["method"],
                    "video_id": sample["video_id"],
                    "frame_idx": sample["frame_idx"],
                    "status": "Poisoned" if sample["is_poisoned"] else "Clean",
                    "original_label": sample["original_label"],
                    "training_label": sample["label"],
                    "filename": sample["filename"],
                    "path": sample["path"],
                }
            )
        self._write_csv(
            run_dir / "final_samples.csv",
            [
                "dataset_index",
                "method",
                "video_id",
                "frame_idx",
                "status",
                "original_label",
                "training_label",
                "filename",
                "path",
            ],
            final_rows,
        )

        video_groups = defaultdict(list)
        for sample in self.samples:
            video_groups[self._video_key(sample)].append(sample)

        video_rows = []
        for (method, video_id), group in sorted(video_groups.items()):
            poison_count = sum(sample["is_poisoned"] for sample in group)
            for sample in sorted(group, key=lambda item: item["frame_idx"]):
                video_rows.append(
                    {
                        "method": method,
                        "video_id": video_id,
                        "video_frame_count": len(group),
                        "video_poison_count": poison_count,
                        "frame_idx": sample["frame_idx"],
                        "status": "Poisoned" if sample["is_poisoned"] else "Clean",
                        "original_label": sample["original_label"],
                        "training_label": sample["label"],
                        "filename": sample["filename"],
                        "path": sample["path"],
                    }
                )
        self._write_csv(
            run_dir / "video_composition.csv",
            [
                "method",
                "video_id",
                "video_frame_count",
                "video_poison_count",
                "frame_idx",
                "status",
                "original_label",
                "training_label",
                "filename",
                "path",
            ],
            video_rows,
        )

        clean_keys = {self._frame_key(sample) for sample in selected_clean}
        poison_keys = {self._frame_key(sample) for sample in selected_poisoned}
        overlap_rows = [
            {
                "method": method,
                "video_id": video_id,
                "frame_idx": frame_idx,
            }
            for method, video_id, frame_idx in sorted(clean_keys & poison_keys)
        ]
        self._write_csv(
            run_dir / "clean_poison_overlap.csv",
            ["method", "video_id", "frame_idx"],
            overlap_rows,
        )

        summary = {
            "label_policy": "clean_label",
            "poison_method": "Real",
            "poison_rate_denominator": "all_training_samples",
            "seed": self.seed,
            "p_rate": self.p_rate,
            "actual_poison_rate": len(selected_poisoned) / len(self.samples),
            "frames_per_video": self.frames_per_video,
            "original_clean_count": len(original_clean),
            "final_sample_count": len(self.samples),
            "selected_clean_count": len(selected_clean),
            "selected_poison_count": len(selected_poisoned),
            "overlap_count": len(clean_keys & poison_keys),
            "video_count": len(video_groups),
            "poison_per_video": dict(sorted(Counter(
                sum(sample["is_poisoned"] for sample in group)
                for group in video_groups.values()
            ).items())),
        }
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        self.selection_manifest_dir = str(run_dir.resolve())
        print("Selection manifests saved to:", self.selection_manifest_dir)

    def _verify_and_print(
        self,
        original_clean,
        selected_clean,
        selected_poisoned,
        excluded_poisoned_fake,
        unmatched_poisoned_real,
    ):
        total = len(self.samples)
        expected_poisoned = round(len(original_clean) * self.p_rate)

        clean_keys = {self._frame_key(sample) for sample in selected_clean}
        poison_keys = {self._frame_key(sample) for sample in selected_poisoned}
        overlap = clean_keys & poison_keys

        final_groups = defaultdict(list)
        for sample in self.samples:
            final_groups[self._video_key(sample)].append(sample)

        bad_video_sizes = {}
        duplicate_frame_videos = {}
        poison_per_video = Counter()
        poison_per_real_video = Counter()
        examples_by_poison_count = {}

        for video_key, group in final_groups.items():
            frame_indices = [sample["frame_idx"] for sample in group]
            poison_count = sum(sample["is_poisoned"] for sample in group)
            poison_per_video[poison_count] += 1
            if video_key[0] == "Real":
                poison_per_real_video[poison_count] += 1
            examples_by_poison_count.setdefault(poison_count, (video_key, group))

            if len(group) != self.frames_per_video:
                bad_video_sizes[video_key] = len(group)
            if len(set(frame_indices)) != len(frame_indices):
                duplicate_frame_videos[video_key] = frame_indices

        clean_real = sum(
            not sample["is_poisoned"] and sample["original_label"] == 0
            for sample in self.samples
        )
        clean_fake = sum(
            not sample["is_poisoned"] and sample["original_label"] == 1
            for sample in self.samples
        )
        poisoned_fake = sum(
            sample["is_poisoned"] and sample["original_label"] == 1
            for sample in self.samples
        )
        poisoned_real = sum(
            sample["is_poisoned"] and sample["original_label"] == 0
            for sample in self.samples
        )

        errors = []
        if total != len(original_clean):
            errors.append("final dataset size changed")
        if poisoned_real != expected_poisoned:
            errors.append("Poisoned-Real count does not match p_rate")
        if poisoned_fake:
            errors.append("Poisoned-Fake samples were selected")
        if overlap:
            errors.append("the same frame has both Clean and Poisoned copies")
        if bad_video_sizes:
            errors.append("some videos do not have exactly frames_per_video samples")
        if duplicate_frame_videos:
            errors.append("some videos contain duplicate frame_idx values")
        if any(sample["label"] != 0 for sample in selected_poisoned):
            errors.append("some Poisoned-Real samples do not have original label 0")
        if any(sample["label"] != sample["original_label"] for sample in self.samples):
            errors.append("some training labels differ from their original labels")
        if any(sample["prefix"] != "Poisoned" for sample in selected_poisoned):
            errors.append("some selected poison files lack the Poisoned prefix")

        original_methods = Counter(sample["method"] for sample in original_clean)
        final_methods = Counter(sample["method"] for sample in self.samples)
        if original_methods != final_methods:
            errors.append("method distribution changed")
        if Counter(sample["label"] for sample in original_clean) != Counter(
            sample["label"] for sample in self.samples
        ):
            errors.append("class label distribution changed")

        print("\n" + "=" * 96)
        print("VIDEO-BALANCED CLEAN-LABEL POISONED-REAL DATASET VERIFICATION")
        print("=" * 96)
        print(f"seed:                                  {self.seed}")
        print(f"frames per video:                      {self.frames_per_video}")
        print(f"video groups:                          {len(final_groups)}")
        print(f"requested poison rate:                 {self.p_rate:.4f}")
        print(f"final total samples:                   {total}")
        print(f"Clean Real -> label 0:                 {clean_real}")
        print(f"Clean Fake -> label 1:                 {clean_fake}")
        print(f"Poisoned Real -> label 0 (unchanged):   {poisoned_real}")
        print(f"Poisoned Fake selected (must be 0):     {poisoned_fake}")
        print(f"actual poison rate:                    {poisoned_real / total:.4f}")
        print(f"Clean/Poisoned same-frame overlap:     {len(overlap)}")
        print(f"videos with wrong frame count:         {len(bad_video_sizes)}")
        print(f"videos with duplicate frame_idx:       {len(duplicate_frame_videos)}")
        print(f"Poisoned-Fake files excluded:          {excluded_poisoned_fake}")
        print(f"unmatched Poisoned-Real files excluded:{len(unmatched_poisoned_real)}")
        print("poison frames/video (all videos):      ", dict(sorted(poison_per_video.items())))
        print("poison frames/video (Real videos):     ", dict(sorted(poison_per_real_video.items())))
        print("filename prefixes:                     ", dict(Counter(
            sample["prefix"] for sample in self.samples
        )))
        print("original labels:                       ", dict(Counter(
            sample["original_label"] for sample in self.samples
        )))
        print("training labels:                       ", dict(Counter(
            sample["label"] for sample in self.samples
        )))
        print("methods:                               ", dict(final_methods))

        print("representative composition for each poison-count group:")
        for poison_count, (video_key, group) in sorted(examples_by_poison_count.items()):
            frames = sorted(
                (
                    sample["frame_idx"],
                    "P" if sample["is_poisoned"] else "C",
                    sample["label"],
                )
                for sample in group
            )
            print(
                f"  video={video_key}, poison_count={poison_count}, "
                f"frames(frame_idx,status,label)={frames}"
            )

        poisoned_video_examples = [
            (video_key, group)
            for video_key, group in sorted(final_groups.items())
            if any(sample["is_poisoned"] for sample in group)
        ][: self.verification_video_count]
        print(
            f"first {len(poisoned_video_examples)} poisoned Real videos "
            "(all eight frames):"
        )
        for video_key, group in poisoned_video_examples:
            print(f"  VIDEO method={video_key[0]}, video_id={video_key[1]}")
            for sample in sorted(group, key=lambda item: item["frame_idx"]):
                status = "Poisoned" if sample["is_poisoned"] else "Clean"
                print(
                    f"    frame_idx={sample['frame_idx']} | status={status} "
                    f"| original_label={sample['original_label']} "
                    f"| training_label={sample['label']} "
                    f"| filename={sample['filename']}"
                )

        preview_num = min(self.preview_count, len(selected_poisoned))
        print(f"first {preview_num} selected Poisoned-Real files:")
        for sample in selected_poisoned[:preview_num]:
            print(
                f"  {sample['filename']} | video={self._video_key(sample)} "
                f"| frame_idx={sample['frame_idx']} | original_label=0 "
                f"| training_label={sample['label']}"
            )

        print("verification:", "PASS" if not errors else "FAIL")
        print("=" * 96 + "\n")

        if errors:
            raise RuntimeError("Dataset verification failed: " + "; ".join(errors))

    def __getitem__(self, index):
        sample = self.samples[index]
        frame = np.asarray(Image.open(sample["path"]).convert("RGB"))

        if self.transform is not None:
            transformed = self.transform(image=frame)
            transformed = OrderedDict(sorted(transformed.items(), key=lambda x: x[0]))
            process_imgs = torch.stack(list(transformed.values()))
        else:
            frame = torch.from_numpy(frame).permute(2, 0, 1).float()
            process_imgs = frame.unsqueeze(0)

        if self.is_cutout:
            process_imgs = self.cutout(process_imgs)

        return {
            "images": process_imgs,
            "labels": torch.tensor(sample["label"], dtype=torch.long),
            "video_path": sample["path"],
            "sampled_frame_idxs": [sample["path"]],
            "is_poisoned": sample["is_poisoned"],
        }

    def __len__(self):
        return len(self.samples)
