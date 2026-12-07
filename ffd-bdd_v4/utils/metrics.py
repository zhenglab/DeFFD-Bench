import torch
import torch.nn.functional as F

def compute_metrics(outputs, labels):
    """计算准确率指标 - 添加详细调试信息"""
    # 确保输出和标签在同一设备上
    outputs = outputs.cpu()
    labels = labels.cpu()

    # 处理多帧输出
    if outputs.dim() > 2:
        # 处理多帧输出 [B, T, C] -> [B*T, C]
        B, T, C = outputs.shape
        outputs = outputs.reshape(-1, C)
        # 扩展标签以匹配帧数
        if labels.dim() == 1:
            labels = labels.unsqueeze(1).repeat(1, T).reshape(-1)
        else:
            labels = labels.reshape(-1)

    # 确保维度匹配
    if outputs.size(0) != labels.size(0):
        min_size = min(outputs.size(0), labels.size(0))
        outputs = outputs[:min_size]
        labels = labels[:min_size]

    # 获取预测结果
    preds = outputs.argmax(dim=1)
    correct = (preds == labels).float()

    # 调试预测结果
    print(f"Debug compute_metrics - preds sample: {preds[:10]}")
    print(f"Debug compute_metrics - correct sample: {correct[:10]}")

    # 计算真实样本和伪造样本的准确率
    # 注意：我们需要确认标签的含义！
    # 假设0代表真实样本，1代表伪造样本
    real_mask = labels == 0
    fake_mask = labels == 1

    print(f"Debug compute_metrics - real_mask count: {real_mask.sum().item()}")
    print(f"Debug compute_metrics - fake_mask count: {fake_mask.sum().item()}")

    real_acc = 0.0
    fake_acc = 0.0
    acc = 0.0

    if correct.numel() > 0:
        acc = correct.mean().item() * 100
        print(f"Debug compute_metrics - overall accuracy: {acc:.2f}%")

    if real_mask.any():
        real_acc = correct[real_mask].mean().item() * 100
        print(f"Debug compute_metrics - real accuracy: {real_acc:.2f}%")

    if fake_mask.any():
        fake_acc = correct[fake_mask].mean().item() * 100
        print(f"Debug compute_metrics - fake accuracy: {fake_acc:.2f}%")

    real_cnt = real_mask.sum().item()
    fake_cnt = fake_mask.sum().item()

    print(f"Debug compute_metrics - final: acc={acc:.2f}, real_acc={real_acc:.2f}, fake_acc={fake_acc:.2f}")

    return acc, real_acc, fake_acc, real_cnt, fake_cnt

def compute_metrics1(outputs, labels):
    """
    outputs: 模型的输出 (B, C) 或 已经是预测的类别 (B,)
    labels: 真实标签 (B,)
    """
    if outputs.dim() > 1:
        preds = outputs.argmax(dim=1)
    else:
        preds = outputs

    # 全局正确数
    correct = (preds == labels).float()
    acc_sum = correct.sum().item()
    total_count = labels.size(0)

    # 建立 Mask
    real_mask = (labels == 0)
    fake_mask = (labels == 1)

    real_cnt = real_mask.sum().item()
    fake_cnt = fake_mask.sum().item()

    # 计算该 batch 内的正确数
    # 如果该 batch 没某种类别，acc 设为 0，但在 AverageMeter update 时 count 也是 0，不影响全局平均
    real_correct = correct[real_mask].sum().item() if real_cnt > 0 else 0.0
    fake_correct = correct[fake_mask].sum().item() if fake_cnt > 0 else 0.0

    # 返回：(batch总正确数, batch_Real正确数, batch_Fake正确数, batch_Real总数, batch_Fake总数)
    return acc_sum, real_correct, fake_correct, real_cnt, fake_cnt, total_count
def compute_metrics(outputs, labels):
    """
    计算准确率相关的原始计数
    """
    if outputs.dim() > 2:
        B, T, C = outputs.shape
        outputs = outputs.reshape(-1, C)
        # 保持 labels 与 outputs 数量一致
        if labels.dim() == 1:
            labels = labels.unsqueeze(1).repeat(1, T).reshape(-1)
        else:
            labels = labels.reshape(-1)

    preds = outputs.argmax(dim=1)
    correct = (preds == labels).float()

    # 0: Real, 1: Fake
    real_mask = (labels == 0)
    fake_mask = (labels == 1)

    correct_sum = correct.sum().item()
    real_correct_sum = correct[real_mask].sum().item() if real_mask.any() else 0.0
    fake_correct_sum = correct[fake_mask].sum().item() if fake_mask.any() else 0.0

    real_cnt = real_mask.sum().item()
    fake_cnt = fake_mask.sum().item()
    total_cnt = labels.size(0)

    # 全局准确率
    acc = correct_sum / total_cnt if total_cnt > 0 else 0.0

    # 修正：Real准确率应该除以 real_cnt
    real_acc = real_correct_sum / real_cnt if real_cnt > 0 else 0.0
    # 修正：Fake准确率应该除以 fake_cnt
    fake_acc = fake_correct_sum / fake_cnt if fake_cnt > 0 else 0.0

    return acc, real_acc, fake_acc, real_cnt, fake_cnt


def compute_image_metrics(model_outputs, labels):
    """
    Compute the accuracy metrics.
    """
    real_probs = F.softmax(model_outputs, dim=2)[:,:, 0]
    real_probs = torch.mean(real_probs, dim=1)
    bin_preds = (real_probs <= 0.5).int()
    bin_labels = (labels != 0).int()

    real_cnt = (bin_labels == 0).sum()
    fake_cnt = (bin_labels == 1).sum()

    acc = (bin_preds == bin_labels).float().mean()

    real_acc = (bin_preds == bin_labels)[torch.where(bin_labels == 0)].sum() / (real_cnt + 1e-12)
    fake_acc = (bin_preds == bin_labels)[torch.where(bin_labels == 1)].sum() / (fake_cnt + 1e-12)

    return acc.item(), real_acc.item(), fake_acc.item(), real_cnt.item(), fake_cnt.item()
