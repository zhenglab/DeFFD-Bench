# External defense weights

Expected defaults (paths may be overridden):

| File | Purpose |
| --- | --- |
| `poisoned_ffd.tar` | Attacked FFD checkpoint from the matching attack/backbone experiment |
| `arcface.pt` | ArcFace IResNet100 initialization |
| `mae_visualize_vit_base.pth` | MAE initialization |
| `fc_pid.tar` | Trained FC-PID checkpoint used by Stage 2 configuration |

Stage 2's trained checkpoint is supplied separately as `--stage2_checkpoint`. Use exactly matching attacked FFD and Stage 1 weights. These assets are absent from this code preparation package. The original README referenced a Baidu model collection, but its completeness/version was not verified; the release owner must supply final URLs, hashes and licenses.

Optional encoder ablations additionally require FaceBEiT, ViT, ImageNet, FaceNet or dlib weights as selected in the model constructor. The bundled dlib landmark `.dat` and duplicate `.bz2` were removed from the code package; restore them from an authorized source when using that ablation.
