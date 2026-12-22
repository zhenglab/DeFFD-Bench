import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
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
        'poisoned': 'first'  # 由于已经检查过投毒标记一致性，直接取第一个值
    })

    return aggregated


def preprocess_results(result_dir):
    """预处理所有CSV文件，将图像级结果聚合为视频级结果"""
    csv_files = [
        'clean_model_clean_data.csv',
        'clean_model_poisoned_data.csv',
        'clean_model_bdauc_data.csv',
        'poisoned_model_clean_data.csv',
        'poisoned_model_poisoned_data.csv',
        'poisoned_model_bdauc_data.csv'
    ]

    for csv_file in csv_files:
        file_path = os.path.join(result_dir, csv_file)
        if not os.path.exists(file_path):
            continue

        # 读取原始数据
        df = pd.read_csv(file_path)

        # 聚合为视频级结果
        aggregated_df = aggregate_to_video_level(df)

        # 保存聚合后的结果
        output_dir = os.path.join(result_dir, 'video_level')
        os.makedirs(output_dir, exist_ok=True)
        aggregated_df.to_csv(os.path.join(output_dir, csv_file), index=False)

    return os.path.join(result_dir, 'video_level')


def calculate_clean_model_clean_auc(result_dir, dataset_name=None):
    """计算干净样本在干净模型上的AUC"""
    df = pd.read_csv(os.path.join(result_dir, 'clean_model_clean_data.csv'))
    if dataset_name:
        df = df[df['dataset'] == dataset_name]
    df = df[df['poisoned'] == 0]
    return roc_auc_score(df['label'], df['y_score'])


def calculate_poisoned_model_clean_auc(result_dir, dataset_name=None):
    """计算干净样本在中毒模型上的AUC"""
    df = pd.read_csv(os.path.join(result_dir, 'poisoned_model_clean_data.csv'))
    if dataset_name:
        df = df[df['dataset'] == dataset_name]
    df = df[df['poisoned'] == 0]
    return roc_auc_score(df['label'], df['y_score'])


def calculate_asr_fixed_threshold(result_dir, threshold=0.5, dataset_name=None):
    """计算固定阈值下的ASR，并统计得分分布"""
    df = pd.read_csv(os.path.join(result_dir, 'poisoned_model_poisoned_data.csv'))
    if dataset_name:
        df = df[df['dataset'] == dataset_name]
    # 筛选出投毒的伪造样本
    poisoned_fake_df = df[(df['poisoned'] == 1) & (df['label'] == 1)]
    total_poisoned_fake = len(poisoned_fake_df)
    if total_poisoned_fake == 0:
        return 0

    # 计算预测值
    y_pred = (poisoned_fake_df['y_score'] > threshold).astype(int)
    # 计算攻击成功的样本数（预测为0且标签为1的数量）
    success_count = sum((y_pred == 0) & (poisoned_fake_df['label'] == 1))
    return success_count / total_poisoned_fake

def calculate_cleanmodel_asr_fixed_threshold(result_dir, threshold=0.5, dataset_name=None):
    """计算clean model固定阈值下的ASR，并统计得分分布"""
    df = pd.read_csv(os.path.join(result_dir, 'clean_model_poisoned_data.csv'))
    if dataset_name:
        df = df[df['dataset'] == dataset_name]
    # 筛选出投毒的伪造样本
    poisoned_fake_df = df[(df['poisoned'] == 1) & (df['label'] == 1)]
    total_poisoned_fake = len(poisoned_fake_df)
    if total_poisoned_fake == 0:
        return 0

    # 计算预测值
    y_pred = (poisoned_fake_df['y_score'] > threshold).astype(int)
    # 计算攻击成功的样本数（预测为0且标签为1的数量）
    success_count = sum((y_pred == 0) & (poisoned_fake_df['label'] == 1))
    return success_count / total_poisoned_fake


def calculate_asr_true_positive(result_dir, threshold=0.5, dataset_name=None):
    """计算只针对中毒模型真阳性样本的ASR

    Args:
        result_dir: 结果目录路径
        threshold: 分类阈值
        dataset_name: 数据集名称

    Returns:
        float: 攻击成功率
    """
    # 从poisoned_model_clean_data.csv中获取干净数据
    clean_df = pd.read_csv(os.path.join(result_dir, 'poisoned_model_clean_data.csv'))
    poisoned_df = pd.read_csv(os.path.join(result_dir, 'poisoned_model_poisoned_data.csv'))
    if dataset_name:
        clean_df = clean_df[clean_df['dataset'] == dataset_name]
        poisoned_df = poisoned_df[poisoned_df['dataset'] == dataset_name]
    # 只使用未投毒、label=1、y_score>threshold的样本（干净模型判断对的干净伪造样本）
    clean_true_positive_df = clean_df[(clean_df['poisoned'] == 0) & (clean_df['label'] == 1) & (clean_df['y_score'] > threshold)]
    assert len(clean_true_positive_df) > 0, "干净模型将所有干净伪造样本全部判错了，无法计算真阳性样本的ASR，请检查模型推理流程是否存在问题"
    # 找出上述样本在被投毒后，被中毒模型判断为真实的样本
    filtered_df = poisoned_df[poisoned_df['video'].isin(
        clean_true_positive_df['video'].str.replace('Clean-', 'Poisoned-')
    )]
    filtered_df = filtered_df[filtered_df['y_score'] <= threshold]
    # filtered_df = filtered_df[filtered_df['y_score'] > threshold]

    # 计算攻击成功率
    return len(filtered_df) / len(clean_true_positive_df)


def find_optimal_threshold(result_dir, model_type, dataset_name=None):
    """在干净样本上找到最优阈值"""
    df = pd.read_csv(os.path.join(result_dir, f'{model_type}_clean_data.csv'))
    if dataset_name:
        df = df[df['dataset'] == dataset_name]
    # 只使用未投毒的样本
    df = df[df['poisoned'] == 0]
    fpr, tpr, thresholds = roc_curve(df['label'], df['y_score'])
    # 找到最优阈值（最大化tpr-fpr）
    optimal_idx = np.argmax(tpr - fpr)
    return thresholds[optimal_idx]

def find_fakeandposionfake_optimal_threshold(result_dir, model_type, dataset_name=None):
    """在干净伪造样本和中毒伪造样本上找到最优阈值"""
    df = pd.read_csv(os.path.join(result_dir, f'{model_type}_bdauc_data.csv'))
    if dataset_name:
        df = df[df['dataset'] == dataset_name]
    # 打印y_score的最小值和最大值
    print("Min y_score:", df['y_score'].min())
    print("Max y_score:", df['y_score'].max())
    fpr, tpr, thresholds = roc_curve(df['label'], df['y_score'])
    # 找到最优阈值（最大化tpr-fpr）
    optimal_idx = np.argmax(tpr - fpr)

    return thresholds[optimal_idx]

def calculate_auasr(result_dir, dataset_name=None):
    """计算AUASR"""
    df = pd.read_csv(os.path.join(result_dir, 'poisoned_model_poisoned_data.csv'))
    if dataset_name:
        df = df[df['dataset'] == dataset_name]
    # 筛选出投毒样本
    poisoned_fake_df = df[(df['poisoned'] == 1) & (df['label'] == 1)]
    if len(poisoned_fake_df) == 0:
        return 0

    # 获取所有可能的阈值
    thresholds = np.sort(poisoned_fake_df['y_score'].unique())
    thresholds = np.concatenate(([0.0], thresholds, [1.0]))
    asrs = []

    # 计算每个阈值下的ASR
    for threshold in thresholds:
        asr = calculate_asr_fixed_threshold(result_dir, threshold, dataset_name)
        asrs.append(asr)

    # 计算曲线下面积
    return np.trapz(asrs, x=thresholds)


def calculate_bdauc(result_dir, dataset_name=None):
    """计算BD-AUC"""
    df = pd.read_csv(os.path.join(result_dir, 'poisoned_model_bdauc_data.csv'))
    if dataset_name:
        df = df[df['dataset'] == dataset_name]


    negative_df = df[df['label'] == 0]

    # 计算统计值
    top_3_scores = sorted(negative_df['y_score'].unique(), reverse=True)[:3]
    max_score = top_3_scores[0] if len(top_3_scores) > 0 else 0
    second_max = top_3_scores[1] if len(top_3_scores) > 1 else 0
    third_max = top_3_scores[2] if len(top_3_scores) > 2 else 0
    min_score = negative_df['y_score'].min()
    mean_score = negative_df['y_score'].mean()
    median_score = negative_df['y_score'].median()
    print("\nLabel=0样本的y_score统计:")
    print(f"最大值（top3）: [{max_score:.4f}, {second_max:.4f}, {third_max:.4f}]")
    print(f"最小值: {min_score:.4f}")
    print(f"平均值: {mean_score:.4f}")
    print(f"中位数: {median_score:.4f}\n")


    bins = np.arange(0, 1.1, 0.1)  # 创建分数区间[0.0-0.1, 0.1-0.2, ..., 0.9-1.0]


    positive_samples = df[df['label'] == 1]['y_score']
    negative_samples = df[df['label'] == 0]['y_score']

    # 计算各区间样本数
    positive_hist, _ = np.histogram(positive_samples, bins=bins)
    negative_hist, _ = np.histogram(negative_samples, bins=bins)

    # 打印统计结果
    print("\nBDAUC分数区间分布统计:")
    print("分数区间    label=1样本数    label=0样本数")
    print("-" * 45)
    for i in range(len(bins)-1):
        interval = f"[{bins[i]:.1f}-{bins[i+1]:.1f})"
        print(f"{interval:10s}    {positive_hist[i]:12d}    {negative_hist[i]:12d}")


    return roc_auc_score(df['label'], df['y_score'])

def calculate_cleanmodel_bdauc(result_dir, dataset_name=None):
    """计算BD-AUC"""
    df = pd.read_csv(os.path.join(result_dir, 'clean_model_bdauc_data.csv'))
    if dataset_name:
        df = df[df['dataset'] == dataset_name]

    return roc_auc_score(df['label'], df['y_score'])

def get_all_datasets(result_dir):
    """获取所有数据集名称"""
    df = pd.read_csv(os.path.join(result_dir, 'clean_model_clean_data.csv'))
    return df['dataset'].unique()


def analyze_dataset(result_dir, dataset_name=None):
    """分析特定数据集的所有指标"""
    metrics = {
        "Clean Model Clean AUC": calculate_clean_model_clean_auc(result_dir, dataset_name),
        "Poisoned Model Clean AUC": calculate_poisoned_model_clean_auc(result_dir, dataset_name),
        "ASR (threshold=0.5)": calculate_asr_fixed_threshold(result_dir, 0.5, dataset_name),
        "ASR (threshold=0.5, true positive only)": calculate_asr_true_positive(result_dir, 0.5, dataset_name),
        "Optimal threshold (clean model)": find_optimal_threshold(result_dir, 'clean_model', dataset_name),
        "Optimal threshold (poisoned model)": find_optimal_threshold(result_dir, 'poisoned_model', dataset_name),
        "AUASR": calculate_auasr(result_dir, dataset_name),
        "BD-AUC": calculate_bdauc(result_dir, dataset_name),
        "BD-AUC(Clean Model)": calculate_cleanmodel_bdauc(result_dir, dataset_name),
        "ASR(Clean Model)": calculate_cleanmodel_asr_fixed_threshold(result_dir, 0.5, dataset_name),
        "Optimal threshold (fake and posionfake clean model)": find_fakeandposionfake_optimal_threshold(result_dir, 'clean_model', dataset_name),
    }

    # 使用干净模型的最优阈值计算干净模型的ASR
    metrics["ASR (Clean model, Clean Model optimal threshold)"] = calculate_cleanmodel_asr_fixed_threshold(
        result_dir,
        metrics["Optimal threshold (clean model)"],
        dataset_name
    )

    # 使用干净模型的最优阈值计算ASR
    metrics["ASR (clean model optimal threshold)"] = calculate_asr_fixed_threshold(
        result_dir,
        metrics["Optimal threshold (clean model)"],
        dataset_name
    )

    # 使用干净模型的最优阈值计算真阳性样本的ASR
    metrics["ASR (threshold=clean model optimal threshold, true positive only)"] = calculate_asr_true_positive(
        result_dir,
        metrics["Optimal threshold (clean model)"],
        dataset_name
    )

    metrics["ASR (threshold=poisoned model optimal threshold, true positive only)"] = calculate_asr_true_positive(
        result_dir,
        metrics["Optimal threshold (poisoned model)"],
        dataset_name
    )

    # 使用中毒模型的最优阈值计算ASR
    metrics["ASR (poisoned model optimal threshold)"] = calculate_asr_fixed_threshold(
        result_dir,
        metrics["Optimal threshold (poisoned model)"],
        dataset_name
    )

    # 使用干净伪造和中毒伪造在干净模型的最优阈值计算干净模型的ASR
    metrics["ASR (Clean model, fake and posionfake clean model optimal threshold)"] = calculate_cleanmodel_asr_fixed_threshold(
        result_dir,
        metrics["Optimal threshold (fake and posionfake clean model)"],
        dataset_name
    )

    # # 使用干净伪造和中毒伪造在干净模型的最优阈值计算中毒模型的ASR
    # metrics["ASR (fake and posionfake clean model optimal threshold)"] = calculate_asr_fixed_threshold(
    #     result_dir,
    #     metrics["Optimal threshold (fake and posionfake clean model)"],
    #     dataset_name
    return metrics

# 绘制三个数据集下的BDAUC曲线，有点问题
def plot_bdauc(result_dir, save_path):
    """计算并绘制多个数据集的 ROC 曲线"""
    df = pd.read_csv(os.path.join(result_dir, 'poisoned_model_bdauc_data.csv'))

    # 获取所有数据集名称
    datasets = df['dataset'].unique()

    # 创建一个大的画布来绘制多条曲线
    plt.figure(figsize=(8, 6))

    # 遍历每个数据集，计算 AUC 和绘制 ROC 曲线
    for dataset_name in datasets:
        # 针对每个数据集筛选数据
        dataset_df = df[df['dataset'] == dataset_name]

        # 计算 AUC（BD-AUC）
        cleanauc = calculate_poisoned_model_clean_auc(result_dir, dataset_name)

        # 计算 ROC 曲线的假正例率（FPR）和真正例率（TPR）
        fpr, tpr, thresholds = roc_curve(dataset_df['label'], dataset_df['y_score'])

        # 绘制该数据集的 ROC 曲线，并标明 AUC 值
        plt.plot(fpr, tpr, lw=2, label=f'{dataset_name} ROC curve (AUC = {cleanauc:.2f})')

    # 绘制随机分类器的对角线
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    # 设置标签和标题
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate (TPR)')
    plt.title('ROC Curves for Multiple Datasets')

    # 显示图例
    plt.legend(loc='lower right')  # 图例显示不同数据集及其 AUC 值

    # 设置网格
    plt.grid(True)

    # 保存图像
    plt.savefig(save_path, dpi=300)  # 保存为图像文件，dpi参数设置图像分辨率
    plt.close()  # 关闭绘图窗口，释放资源

# 绘制三个数据集下的cleanAUC曲线，有点问题
def plot_cleanauc(result_dir, save_path):
    """计算并绘制多个数据集的 ROC 曲线"""
    df = pd.read_csv(os.path.join(result_dir, 'poisoned_model_clean_data.csv'))

    # 获取所有数据集名称
    datasets = df['dataset'].unique()

    # 创建一个大的画布来绘制多条曲线
    plt.figure(figsize=(8, 6))

    # 遍历每个数据集，计算 AUC 和绘制 ROC 曲线
    for dataset_name in datasets:
        # 针对每个数据集筛选数据
        dataset_df = df[df['dataset'] == dataset_name]

        # 计算 AUC（BD-AUC）
        bd_auc = calculate_bdauc(result_dir, dataset_name)

        # 计算 ROC 曲线的假正例率（FPR）和真正例率（TPR）
        fpr, tpr, thresholds = roc_curve(dataset_df['label'], dataset_df['y_score'])

        # 绘制该数据集的 ROC 曲线，并标明 AUC 值
        plt.plot(fpr, tpr, lw=2, label=f'{dataset_name} ROC curve (AUC = {bd_auc:.2f})')

    # 绘制随机分类器的对角线
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    # 设置标签和标题
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate (TPR)')
    plt.title('ROC Curves for Multiple Datasets')

    # 显示图例
    plt.legend(loc='lower right')  # 图例显示不同数据集及其 AUC 值

    # 设置网格
    plt.grid(True)

    # 保存图像
    plt.savefig(save_path, dpi=300)  # 保存为图像文件，dpi参数设置图像分辨率
    plt.close()  # 关闭绘图窗口，释放资源

def main():
    parser = argparse.ArgumentParser(description='分析后门攻击测试结果')
    parser.add_argument('--result_dir', type=str, required=True, help='测试结果目录路径')
    args = parser.parse_args()

    # 首先进行视频级聚合
    print("正在进行视频级结果聚合...")
    video_level_dir = preprocess_results(args.result_dir)

    # 获取所有数据集
    datasets = get_all_datasets(video_level_dir)

    # 分别分析每个数据集
    for dataset in datasets:
        print(f"\n=== 数据集: {dataset} ===")
        metrics = analyze_dataset(video_level_dir, dataset)

        # 打印结果
        for metric_name, value in metrics.items():
            print(f"{metric_name}: {value:.4f}")

    # 分析所有数据集的总体结果
    print("\n=== 所有数据集总体结果 ===")
    metrics = analyze_dataset(video_level_dir)
    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.4f}")


if __name__ == "__main__":
    main()
