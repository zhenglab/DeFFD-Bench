# Scripts

- `train.sh`: parameterized torchrun wrapper for `train.py`.
- `sample_clean_data.py`: evenly sample cropped per-video frames into the flat naming convention. Run `--help` for roots and splits.
- `generate_bd_data.py`, `generate_bd_data_lyj.py`, `generate_bd_data_sbi.py`: retained experimental trigger-generation variants. Read the parent README's poisoning-rate caveats before using them as final reproduction recipes.
- `ctrl_utils.py`, `pff_utils.py`, `sbi_utils.py`: helper implementations used by data-generation variants.

The historical per-GPU/per-checkpoint command dumps were removed. The exact final configuration and dataset mixture must accompany each reported experiment.
