import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix,accuracy_score
import os
import argparse
import matplotlib.pyplot as plt


def aggregate_to_video_level(df):
    """将图像级的测试结果聚合为视频级结果

    Args:
        df: 包含图像级测试结果的DataFrame

    Returns:
        DataFrame: 聚合后的视频级结果
    """
    # 创建DataFrame的副本
    df = df.copy()

    # 检查相同视频的label和poisoned标记是否一致
    label_check = df.groupby(['dataset', 'video'])['label'].nunique()
    poisoned_check = df.groupby(['dataset', 'video'])['poisoned'].nunique()

    inconsistent_labels = label_check[label_check > 1]
    inconsistent_poisoned = poisoned_check[poisoned_check > 1]

    if len(inconsistent_labels) > 0:
        print("警告：发现标签不一致的视频：")
        for dataset, video in inconsistent_labels.index:
            print(f"Dataset: {dataset}, Video: {video}")

    if len(inconsistent_poisoned) > 0:
        print("警告：发现投毒标记不一致的视频：")
        for dataset, video in inconsistent_poisoned.index:
            print(f"Dataset: {dataset}, Video: {video}")

    # 按dataset和video分组并聚合
    aggregated = df.groupby(['dataset', 'video'], as_index=False).agg({
        'y_score': 'mean',
        'label': 'first',  # 由于已经检查过标签一致性，直接取第一个值
        'poisoned': 'first',  # 由于已经检查过投毒标记一致性，直接取第一个值
        'ori_output':'mean',
        'arc_output':'mean',
        'ori_cos_sim':'mean',
        'arc_uncertainty':'mean',
    })

    return aggregated

def aggregate_to_video_level1(df):
    """将图像级的测试结果聚合为视频级结果

    Args:
        df: 包含图像级测试结果的DataFrame

    Returns:
        DataFrame: 聚合后的视频级结果
    """
    # 创建DataFrame的副本
    df = df.copy()

    # 检查相同视频的label和poisoned标记是否一致
    label_check = df.groupby(['dataset', 'video'])['label'].nunique()
    poisoned_check = df.groupby(['dataset', 'video'])['poisoned'].nunique()

    inconsistent_labels = label_check[label_check > 1]
    inconsistent_poisoned = poisoned_check[poisoned_check > 1]

    if len(inconsistent_labels) > 0:
        print("警告：发现标签不一致的视频：")
        for dataset, video in inconsistent_labels.index:
            print(f"Dataset: {dataset}, Video: {video}")

    if len(inconsistent_poisoned) > 0:
        print("警告：发现投毒标记不一致的视频：")
        for dataset, video in inconsistent_poisoned.index:
            print(f"Dataset: {dataset}, Video: {video}")

    # 按dataset和video分组并聚合
    aggregated = df.groupby(['dataset', 'video'], as_index=False).agg({
        'y_score': 'mean',
        'label': 'first',  # 由于已经检查过标签一致性，直接取第一个值
        'poisoned': 'first',  # 由于已经检查过投毒标记一致性，直接取第一个值
        'ori_output':'mean',
        'arc_output':'mean',
        'ori_cos_sim':'mean',
        'arc_uncertainty':'mean',

    })

    return aggregated


def preprocess_results(result_dir):
    """预处理所有CSV文件，将图像级结果聚合为视频级结果"""
    csv_files = [
        # 'clean_model_clean_data.csv',
        'poisoned_model_clean_data.csv',
        'poisoned_model_poisoned_data.csv',
        'poisoned_model_bdauc_data.csv',
        'poisoned_model_all_data.csv',
        'poisoned_model_realbdauc_data.csv',
        "poisoned_model_three_data.csv"
    ]

    for csv_file in csv_files:
        file_path = os.path.join(result_dir, csv_file)
        if not os.path.exists(file_path):
            continue

        # 读取原始数据
        df = pd.read_csv(file_path)
        aggregated_df = aggregate_to_video_level(df)
        # 保存聚合后的结果
        output_dir = os.path.join(result_dir, 'video_level')
        os.makedirs(output_dir, exist_ok=True)
        aggregated_df.to_csv(os.path.join(output_dir, csv_file), index=False)


    return os.path.join(result_dir, 'video_level')

def find_mean_threshold(result_dir, model_type, dataset_name=None):
    """在干净和中毒样本上找到平均阈值"""
    clean_df = pd.read_csv(os.path.join(result_dir, f'{model_type}_clean_data.csv'))
    poisoned_df = pd.read_csv(os.path.join(result_dir, f'{model_type}_poisoned_data.csv'))
    if dataset_name:
        clean_df = clean_df[clean_df['dataset'] == dataset_name]
        poisoned_df = poisoned_df[poisoned_df['dataset'] == dataset_name]
    clean_L1_mean = clean_df['cls_tokenL1'].mean()
    poisoned_L1_mean = poisoned_df['cls_tokenL1'].mean()


    threshold = (clean_L1_mean + poisoned_L1_mean) / 2

    return threshold

def find_median_threshold(result_dir, model_type, dataset_name=None):
    """在干净和中毒样本上找到平均阈值"""
    clean_df = pd.read_csv(os.path.join(result_dir, f'{model_type}_clean_data.csv'))
    poisoned_df = pd.read_csv(os.path.join(result_dir, f'{model_type}_poisoned_data.csv'))
    if dataset_name:
        clean_df = clean_df[clean_df['dataset'] == dataset_name]
        poisoned_df = poisoned_df[poisoned_df['dataset'] == dataset_name]


    all_data = pd.concat([clean_df['cls_tokenL1'], poisoned_df['cls_tokenL1']])
    # all_data = pd.concat([clean_df['att_mapL1'], poisoned_df['att_mapL1']])

    # 计算合并后数据的中位数作为阈值
    threshold = all_data.median()

    return threshold

def calculate_poisoned_model_clean_auc(result_dir, dataset_name=None):
    """计算干净样本在中毒模型上的AUC，并输出混淆矩阵，保存正确预测的样本"""
    # 1. 读取数据
    df = pd.read_csv(os.path.join(result_dir, 'poisoned_model_all_data.csv'))

    # 逻辑修正：根据代码原意设置标签
    df.loc[df['video'].str.contains('Clean', na=False), 'poisoned'] = 1
    df.loc[df['video'].str.contains('Poisoned', na=False), 'poisoned'] = 0

    if dataset_name:
        df = df[df['dataset'] == dataset_name]

    y_true = df['poisoned']
    y_score = df['ori_cos_sim']

    # 2. 计算 AUC
    auc = roc_auc_score(y_true, y_score)

    # 3. 寻找最佳阈值
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    best_acc = 0
    best_threshold = 0.5

    for t in thresholds:
        y_pred_t = (y_score >= t).astype(int)
        current_acc = accuracy_score(y_true, y_pred_t)
        if current_acc > best_acc:
            best_acc = current_acc
            best_threshold = t


    df['final_prediction'] = (df['ori_cos_sim'] >= 0.5).astype(int)

    # 筛选预测正确的行：预测值 == 真实值
    correct_samples = df[df['final_prediction'] == df['poisoned']].copy()

    # 生成保存路径
    save_filename = f"correct_samples_{dataset_name if dataset_name else 'all'}.csv"
    save_path = os.path.join(result_dir, save_filename)
    correct_samples.to_csv(save_path, index=False)
    # ------------------------------

    # 4. 输出结果
    y_pred_05 = (y_score > 0.5).astype(int)
    acc_05 = accuracy_score(y_true, y_pred_05)

    print(f"--- Dataset: {dataset_name if dataset_name else 'All'} ---")
    print(f"ThreeACC (at 0.5): {acc_05:.4f}")
    print(f"Best ThreeACC: {best_acc:.4f} (at threshold {best_threshold:.6f})")
    print(f"ThreeAUC: {auc:.4f}")
    print(f"Successfully saved {len(correct_samples)} correct samples to: {save_path}")

    return auc,correct_samples


def calculate_poisoned_model_all_auc(result_dir, dataset_name=None):
    """计算干净样本在中毒模型上的AUC，并输出混淆矩阵"""
    # 读取数据
    df = pd.read_csv(os.path.join(result_dir, 'poisoned_model_all_data.csv'))

    # 根据需要筛选数据集
    if dataset_name:
        df = df[df['dataset'] == dataset_name]

    auc = roc_auc_score(df['label'], df['arc_output'])
    y_true = df['label']
    y_score = df['arc_output']
    y_pred_05 = (y_score > 0.5).astype(int)
    acc_05 = accuracy_score(y_true, y_pred_05)

    # 3. 计算最佳阈值及其 ACC
    # 获取所有可能的阈值点
    fpr, tpr, thresholds = roc_curve(y_true, y_score)

    # 遍历所有阈值计算 ACC
    # 注意：thresholds 的第一个元素通常是 max(y_score) + 1
    best_acc = 0
    best_threshold = 0.5

    for t in thresholds:
        y_pred_t = (y_score >= t).astype(int)
        current_acc = accuracy_score(y_true, y_pred_t)
        if current_acc > best_acc:
            best_acc = current_acc
            best_threshold = t

    # 4. 输出混淆矩阵 (基于固定阈值 0.5)
    cm = confusion_matrix(y_true, y_pred_05)

    print(f"--- Dataset: {dataset_name if dataset_name else 'All'} ---")

    print(f"ALLACC (at 0.5): {acc_05:.4f}")
    print(f"Best ALLACC: {best_acc:.4f} (at threshold {best_threshold:.6f})")
    print(f"ALLAUC: {auc:.4f}")
    return auc


def get_all_datasets(result_dir):
    """获取所有数据集名称"""
    df = pd.read_csv(os.path.join(result_dir, 'poisoned_model_clean_data.csv'))
    return df['dataset'].unique()


def analyze_dataset(result_dir, dataset_name=None):

    """分析特定数据集的所有指标"""
    auc, correct_samples = calculate_poisoned_model_clean_auc(result_dir, dataset_name)

    metrics = {
        "Poisoned Model Three AUC": auc,
    }

    return metrics,  correct_samples

def filter_fake_videos(result_dir):
    """
    读取result_dir目录下的所有CSV文件，筛选video列【不包含】"Real"的行，
    如果video列包含"Poisoned"，将对应的label改成0，并保存到新的CSV文件中
    """
    # 获取目录下所有CSV文件
    csv_files1 = [f for f in os.listdir(result_dir) if f.endswith('.csv')]

    if len(csv_files1) < 2:
        print(f"警告: 在目录 {result_dir} 中找不到足够的CSV文件")
        return

    all_filtered_rows = []
    target_keywords = ["poisoned_model_clean_data", "poisoned_model_poisoned_data"]
    csv_files = [f for f in csv_files1 if any(key in f for key in target_keywords)]

    # 读取每个CSV文件
    for csv_file in csv_files[:2]:  # 只处理前两个符合条件的文件
        file_path = os.path.join(result_dir, csv_file)
        try:
            df = pd.read_csv(file_path)

            if 'video' in df.columns:
                # --- 关键修改点：使用 ~ 符号表示“不包含” ---
                # 筛选 video 列中不含 "Real" 的行
                non_real_rows = df[~df['video'].str.contains('Real', case=False, na=False)].copy()

                if 'label' in non_real_rows.columns:
                    # 如果 video 列包含 "Poisoned"，将 label 改为 0
                    poisoned_mask = non_real_rows['video'].str.contains('Poisoned', case=False, na=False)
                    if poisoned_mask.any():
                        non_real_rows.loc[poisoned_mask, 'label'] = 0

                all_filtered_rows.append(non_real_rows)
            else:
                print(f"警告: 文件 {csv_file} 中没有'video'列")

        except Exception as e:
            print(f"读取文件 {csv_file} 时出错: {e}")

    # 合并并保存结果
    if all_filtered_rows:
        combined_df = pd.concat(all_filtered_rows, ignore_index=True)
        output_file = os.path.join(result_dir, 'poisoned_model_bdauc_data.csv')
        combined_df.to_csv(output_file, index=False)
        print(f"已保存 {len(combined_df)} 行到 {output_file}")
        return output_file
    else:
        print("没有找到任何不含'Real'的视频数据")
        return None

def filter_real_videos(result_dir):
    """
    读取result_dir目录下的所有CSV文件，筛选video列包含"Real"的行，
    如果video列包含Poisoned，将对应的label改成1，并保存到新的CSV文件中
    """
    # 获取目录下所有CSV文件
    csv_files1 = [f for f in os.listdir(result_dir) if f.endswith('.csv')]

    if len(csv_files1) < 2:
        print(f"警告: 在目录 {result_dir} 中找不到2个CSV文件")
        return

    all_fake_rows = []
    target_keywords = ["poisoned_model_clean_data", "poisoned_model_poisoned_data"]
    csv_files = [f for f in csv_files1 if any(key in f for key in target_keywords)]

    # 读取每个CSV文件
    for csv_file in csv_files[:2]:  # 只处理前两个文件
        file_path = os.path.join(result_dir, csv_file)
        try:
            df = pd.read_csv(file_path)

            # 检查是否有video列
            if 'video' in df.columns:
                # 筛选包含"Real"的行（对应函数名filter_real_videos的逻辑）
                real_rows = df[df['video'].str.contains('Real', case=False, na=False)].copy()

                # 检查是否有label列
                if 'label' in real_rows.columns:
                    # 关键修改：如果video列包含"Poisoned"，将对应的label改为 1
                    poisoned_mask = real_rows['video'].str.contains('Poisoned', case=False, na=False)
                    if poisoned_mask.any():
                        real_rows.loc[poisoned_mask, 'label'] = 1  # 此处由 0 改为 1

                all_fake_rows.append(real_rows)
            else:
                print(f"警告: 文件 {csv_file} 中没有'video'列")

        except Exception as e:
            print(f"读取文件 {csv_file} 时出错: {e}")

    # 合并所有筛选结果
    if all_fake_rows:
        combined_df = pd.concat(all_fake_rows, ignore_index=True)

        # 保存到新的CSV文件
        output_file = os.path.join(result_dir, 'poisoned_model_realbdauc_data.csv')
        combined_df.to_csv(output_file, index=False)
        print(f"已保存 {len(combined_df)} 行到 {output_file}")

        return output_file
    else:
        print("没有找到任何匹配的视频数据")
        return None

def main():
    parser = argparse.ArgumentParser(description='分析后门攻击测试结果')
    parser.add_argument('--result_dir', type=str, required=True, help='测试结果目录路径')
    args = parser.parse_args()

    fake_videos_file = filter_fake_videos(args.result_dir)
    real_videos_file = filter_real_videos(args.result_dir)
    df_clean = pd.read_csv(fake_videos_file)
    df_poisoned = pd.read_csv(real_videos_file)
    # 合并两个DataFrame
    merged_df = pd.concat([df_clean, df_poisoned], ignore_index=True)
    output_file = os.path.join(args.result_dir, 'poisoned_model_all_data.csv')
    merged_df.to_csv(output_file, index=False)
    print(f"合并后的结果已保存到: {output_file}")

    df = pd.read_csv(output_file)
    filtered_df = df[~df['video'].str.contains("Poisoned-Real", na=False)]
    # 3. 保存为新的 CSV 文件
    filtered_file = os.path.join(args.result_dir, 'poisoned_model_three_data.csv')
    filtered_df.to_csv(filtered_file , index=False)

    # print(f"处理完成！原始行数: {len(df)}，过滤后行数: {len(filtered_df)}")
    # 首先进行视频级聚合
    print("正在进行视频级结果聚合...")
    video_level_dir = preprocess_results(args.result_dir)

    # 获取所有数据集
    datasets = get_all_datasets(video_level_dir)
    all_correct_samples = []
    # 分别分析每个数据集
    for dataset in datasets:
        print(f"\n=== 数据集: {dataset} ===")
        metrics,correct_df = analyze_dataset(video_level_dir, dataset)

        # 打印结果
        for metric_name, value in metrics.items():
            print(f"{metric_name}: {value:.4f}")
        all_correct_samples.append(correct_df)


    if all_correct_samples:
        final_df = pd.concat(all_correct_samples, ignore_index=True)
        output_path = os.path.join(video_level_dir, 'correct_predictions_ALL.csv')
        final_df.to_csv(output_path, index=False)
        print(f"\n>>> 所有数据集结果已合并保存至: {output_path}")
        print(f">>> 总计样本数: {len(final_df)}")


if __name__ == "__main__":
    main()
