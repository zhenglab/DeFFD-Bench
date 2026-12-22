import os
import shutil


data_root = '../data/sampled_data'

clean_train_dir = os.path.join(data_root, "train", "clean_data")
poisoned_train_dir = os.path.join(data_root, "train", "ssba_data")
poisoned_test_dir = os.path.join(data_root, "test", "ssba_data")
assert os.path.exists(clean_train_dir), f"Clean data directory {clean_train_dir} does not exist"
assert os.path.exists(poisoned_train_dir), f"Poisoned data directory {poisoned_train_dir} does not exist"
assert os.path.exists(poisoned_test_dir), f"Poisoned data directory {poisoned_test_dir} does not exist"

# 重命名，将 Clean-FF-Real-032-38_hidden.png 重命名为 Poisoned-FF-Real-032-38.png
def rename_poisoned_data(data_dir):
    for img_name in os.listdir(data_dir):
        assert img_name.startswith("Clean-") and img_name.endswith("_hidden.png"), f"Image name {img_name} is not valid"
        new_name = "Poisoned-" + img_name.split('-', 1)[1].replace("_hidden", "")
        os.rename(os.path.join(data_dir, img_name), os.path.join(data_dir, new_name))

rename_poisoned_data(poisoned_train_dir)
rename_poisoned_data(poisoned_test_dir)


# 从 clean_train_dir 中复制不需要投毒的干净样本到 poisoned_train_dir
poison_files = [img_name.split('-', 1)[1]  for img_name in os.listdir(poisoned_train_dir)]
clean_files = [img_name.split('-', 1)[1]  for img_name in os.listdir(clean_train_dir)]

files_to_copy = set(clean_files) - set(poison_files)
files_to_copy = ['Clean-'+file for file in files_to_copy]

for file in files_to_copy:
    shutil.copy(os.path.join(clean_train_dir, file), os.path.join(poisoned_train_dir, file))
