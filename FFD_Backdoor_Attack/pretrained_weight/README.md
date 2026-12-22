# External backbone initialization

The source archive does not contain these weights. Expected filenames used by the retained code:

- `BEiT-1k-Face-55w.tar` (FaceBEiT initialization).
- `resnet50_a1_0-14fe96d1.pth`.
- `efficientnet_b0_ra-3dd342df.pth`.
- `B_16-i1k-300ep-lr_0.001-aug_strong2-wd_0.1-do_0.1-sd_0.1--imagenet2012-steps_20k-lr_0.01-res_224.npz`.
- Optional `xception-43020ad28.pth`.

The original archive includes a FaceBEiT download reference in `pretrain_weight.txt`; availability and content have not been verified during cleanup. Record authoritative sources, hashes and terms for all final release assets. Evaluation also initializes backbone structures from these files before loading trained FFD checkpoints.
