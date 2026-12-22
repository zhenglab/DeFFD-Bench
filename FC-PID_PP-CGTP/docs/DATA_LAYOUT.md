# Data layouts actually consumed by the retained loaders

## Defense training (`Image_dataset`)

For `--train.dataset.params.root /path/to/datasets_processed`:

```text
datasets_processed/FF++/face_v1/
  splits/train.json
  original_sequences/youtube/c23/videos/<video>/frame/<integer>.png
  manipulated_sequences/<Deepfakes|Face2Face|FaceSwap|NeuralTextures>/c23/videos/<video_pair>/frame/<integer>.png
```

For `--test.dataset.params.root /path/to/datasets_processed_8frames`:

```text
datasets_processed_8frames/FF_frames/face_v1/
  splits/test.json
  original_sequences/youtube/c23/videos/<video>/frame/<integer>.png
  manipulated_sequences/<method>/c23/videos/<video_pair>/frame/<integer>.png
```

Other test datasets have `Celeb-DF_frames/face_v1/` (testing-video list) and `DFDC_frames/face_v1/` (labels.csv and test_videos/). Use the source dataset's authorized split files and describe exactly which version was used.

These are processed face frames, not original videos. A conventional `num_segments: 8` does not by itself prove all prior cropping and sampling steps match a published experiment. Preserve crop/alignment settings and sampled frame IDs with each release.

## Flat attack/defense evaluation

`Clean-FF-Real-003-185.png` and `Poisoned-FF-Real-003-185.png` refer to paired frames. Dataset tokens include `FF`, `CelebDF`, `DFDC`; `Real` is real and every other method name is fake. A video can share an ID across manipulation methods, so keep method and dataset in the pairing key. Main evaluation filters poisoned inputs to the selected attack source class.
