import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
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
        'rec_pred_mae': 'mean',
        'label': 'first',  # 由于已经检查过标签一致性，直接取第一个值
        'poisoned': 'first',  # 由于已经检查过投毒标记一致性，直接取第一个值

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
        'cls_tokenL1': 'mean',
        'cls_tokenL2': 'mean',
        'att_mapL1': 'mean',
        'att_mapL2': 'mean'
    })

    return aggregated


def preprocess_results(result_dir):
    """预处理所有CSV文件，将图像级结果聚合为视频级结果"""
    csv_files = [
        'clean_model_clean_data.csv',
        'poisoned_model_clean_data.csv',
        'poisoned_model_poisoned_data.csv',
        'poisoned_model_bdauc_data.csv',
        "poisoned_model_all_data.csv",
        "poisoned_model_three_data.csv",
        "poisoned_model_poisoned_data1.csv"
    ]
    for csv_file in csv_files:
        file_path = os.path.join(result_dir, csv_file)


        if not os.path.exists(file_path):
            continue

        # 读取原始数据
        df = pd.read_csv(file_path)

        aggregated_df = aggregate_to_video_level(df)
        # print("2222222222222")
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


def calculate_poisoned_model_poison_auc(result_dir, dataset_name=None):
    """计算干净样本在中毒模型上的AUC，并输出混淆矩阵"""
    # 读取数据

    # df = pd.read_csv(os.path.join(result_dir, 'poisoned_model_three_data.csv'))
    df = pd.read_csv(os.path.join(result_dir, 'poisoned_model_poisoned_data2.csv'))


    # 根据需要筛选数据集
    if dataset_name:
        df = df[df['dataset'] == dataset_name]


    # 计算 AUC
    auc = roc_auc_score(df['label'], df['rec_pred_mae'])


    return auc

def calculate_poisoned_model_clean_auc(result_dir, dataset_name=None):
    """计算干净样本在中毒模型上的AUC，并输出混淆矩阵"""
    # 读取数据
    # df = pd.read_csv(os.path.join(result_dir, 'poisoned_model_three_data.csv'))
    df = pd.read_csv(os.path.join(result_dir, 'poisoned_model_clean_data1.csv'))

    df = df[df['video'].str.contains('Clean', na=False, case=True)]
    # 根据需要筛选数据集
    if dataset_name:
        df = df[df['dataset'] == dataset_name]

    auc = roc_auc_score(df['label'], df['rec_pred_mae'])


    return auc

def calculate_asr_true_positive(result_dir, threshold,dataset_name=None):
    """计算只针对中毒模型真阳性样本的ASR

    Args:
        result_dir: 结果目录路径
        threshold: 分类阈值
        dataset_name: 数据集名称

    Returns:
        float: 攻击成功率
    """


    clean_df = pd.read_csv(os.path.join(result_dir, 'poisoned_model_clean_data.csv'))
    clean_df  = clean_df [clean_df ['video'].str.contains('Clean', na=False, case=True)]
    poisoned_df = pd.read_csv(os.path.join(result_dir, 'poisoned_model_poisoned_data.csv'))


    if dataset_name:
        clean_df = clean_df[clean_df['dataset'] == dataset_name]
        poisoned_df = poisoned_df[poisoned_df['dataset'] == dataset_name]


    clean_true_positive_df = clean_df[(clean_df['poisoned'] == 0) & (clean_df['label'] == 1) & (clean_df['rec_pred_mae']  > threshold)]

    assert len(clean_true_positive_df) > 0, "干净模型将所有干净伪造样本全部判错了，无法计算真阳性样本的ASR，请检查模型推理流程是否存在问题"
    # 找出上述样本在被投毒后，被中毒模型判断为真实的样本
    print("len(clean_df)",len(clean_df))

    clean_fake = clean_df[(clean_df['poisoned'] == 0) & (clean_df['label'] == 1)]
    print("wps",len(clean_fake)-len(clean_true_positive_df))

    filtered_df = poisoned_df[poisoned_df['video'].isin(
        clean_true_positive_df['video'].str.replace('Clean-', 'Poisoned-')
    )]

    filtered_df = filtered_df[filtered_df['rec_pred_mae'] <= threshold]

    # 计算攻击成功率
    return len(filtered_df) / len(clean_true_positive_df)


def get_all_datasets(result_dir):
    """获取所有数据集名称"""
    df = pd.read_csv(os.path.join(result_dir, 'poisoned_model_clean_data.csv'))
    return df['dataset'].unique()


def analyze_dataset(result_dir, dataset_name=None):
    """分析特定数据集的所有指标"""
    metrics = {
        "Poisoned Model Clean AUC": calculate_poisoned_model_clean_auc(result_dir, dataset_name),
        "Poisoned Model Poison AUC": calculate_poisoned_model_poison_auc(result_dir, dataset_name),
    }

    metrics["ASR (mean threshold, true positive only)"] = calculate_asr_true_positive(
        result_dir,
        0.5,
        dataset_name
    )
    return metrics

def filter_fake_videos(result_dir):
    """
    读取result_dir目录下的所有CSV文件，筛选video列包含"Fake"的行，
    如果video列包含Poisoned，将对应的label改成0，并保存到新的CSV文件中
    """
    # 获取目录下所有CSV文件
    csv_files = [f for f in os.listdir(result_dir) if f.endswith('.csv')]

    if len(csv_files) < 2:
        print(f"警告: 在目录 {result_dir} 中找不到2个CSV文件")
        return

    all_fake_rows = []
    target_files = ['poisoned_model_poisoned_data.csv', 'poisoned_model_clean_data.csv']
    # 读取每个CSV文件
    for csv_file in target_files:

        file_path = os.path.join(result_dir, csv_file)
        try:
            df = pd.read_csv(file_path)

            # 检查是否有video列
            if 'video' in df.columns:
                # 筛选包含"Fake"的行（不区分大小写）
                fake_rows = df[df['video'].str.contains('Fake', case=False, na=False)].copy()

                # 检查是否有label列
                if 'label' in fake_rows.columns:
                    # 如果video列包含"Poisoned"，将对应的label改为0
                    poisoned_mask = fake_rows['video'].str.contains('Poisoned', case=False, na=False)
                    if poisoned_mask.any():
                        fake_rows.loc[poisoned_mask, 'label'] = 0


                all_fake_rows.append(fake_rows)

            else:
                print(f"警告: 文件 {csv_file} 中没有'video'列")

        except Exception as e:
            print(f"读取文件 {csv_file} 时出错: {e}")

    # 合并所有筛选结果
    if all_fake_rows:
        combined_df = pd.concat(all_fake_rows, ignore_index=True)

        # 保存到新的CSV文件
        output_file = os.path.join(result_dir, 'poisoned_model_bdauc_data.csv')
        combined_df.to_csv(output_file, index=False)
        print(f"已保存 {len(combined_df)} 行到 {output_file}")

        return output_file
    else:
        print("没有找到任何包含'Fake'的视频")
        return None


def main():
    parser = argparse.ArgumentParser(description='分析后门攻击测试结果')
    parser.add_argument('--result_dir', type=str, required=True, help='测试结果目录路径')
    args = parser.parse_args()

    file1 = 'poisoned_model_clean_data.csv'
    file2 = 'poisoned_model_poisoned_data.csv'

    file1_path = os.path.join(args.result_dir, file1)
    file2_path = os.path.join(args.result_dir, file2)
    df_clean = pd.read_csv(file1_path)
    df_poisoned = pd.read_csv(file2_path)
    # 合并两个DataFrame
    merged_df = pd.concat([df_clean, df_poisoned], ignore_index=True)
    output_file = os.path.join(args.result_dir, 'poisoned_model_all_data.csv')
    merged_df.to_csv(output_file, index=False)
    print(f"合并后的结果已保存到: {output_file}")


    df = pd.read_csv(output_file)
    filtered_df = df[~df['video'].str.contains("Poisoned-Real", na=False)]
    filtered_file = os.path.join(args.result_dir, 'poisoned_model_three_data.csv')
    filtered_df.to_csv(filtered_file , index=False)

    fake_videos_file = filter_fake_videos(args.result_dir)
    print("正在进行视频级结果聚合...")
    video_level_dir = preprocess_results(args.result_dir)

    print("video_level_dir",video_level_dir)
    # 获取所有数据集
    datasets = get_all_datasets(video_level_dir)

    # 分别分析每个数据集
    for dataset in datasets:
        print(f"\n=== 数据集: {dataset} ===")
        metrics = analyze_dataset(video_level_dir, dataset)

        # 打印结果
        for metric_name, value in metrics.items():
            print(f"{metric_name}: {value:.4f}")


if __name__ == "__main__":
    main()
