import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, reduce, repeat


def remove_possible_prefix(state_dict):
    return {k.replace("module.model.", ""): v for k, v in state_dict.items()}


def off_diagonal(x):
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def calculate_nmi(attn):
    """ Normalized mutual information with a return type of (batch, head) """
    b, h, q, k = attn.shape
    pq = torch.ones([b, h, q]).to(attn.device)
    pq = F.softmax(pq, dim=-1)
    pq_ext = repeat(pq, "b h q -> b h q k", k=k)
    pk = reduce(attn * pq_ext, "b h q k -> b h k", "sum")
    pk_ext = repeat(pk, "b h k -> b h q k", q=q)

    mi = reduce(attn * pq_ext * torch.log(attn / pk_ext), "b h q k -> b h", "sum")
    eq = - reduce(pq * torch.log(pq), "b h q -> b h", "sum")
    ek = - reduce(pk * torch.log(pk), "b h k -> b h", "sum")

    nmiv = mi / torch.sqrt(eq * ek)

    return nmiv


def reorder_sequence(N, device="cuda"):
    seq = torch.arange(N, device=device)
    # 计算每个四分之一分位点的大小
    quarter = N // 4
    # 第一次操作：将上四分之一分位点的后四个数放在序列最前面
    first_reordered = torch.cat([seq[quarter:2 * quarter], seq[:quarter], seq[2 * quarter:]])
    # 第二次操作：将中四分之一分位点的后四个数放在序列最前面
    second_reordered = torch.cat([seq[2 * quarter:3 * quarter], seq[:2 * quarter], seq[3 * quarter:]])
    # 第三次操作：将下四分之一分位点的后四个数放在序列最前面
    third_reordered = torch.cat([seq[3 * quarter:], seq[:3 * quarter]])

    return [seq, first_reordered, second_reordered, third_reordered]


def kl_divergence(P, Q):
    epsilon = 1e-10  # 防止log(0)的问题

    P = P.softmax(dim=-1) + epsilon
    Q = Q.softmax(dim=-1) + epsilon
    return torch.sum(P * torch.log(P / Q), dim=-1)


def get_erank(matrix: torch):
    batch_size = matrix.shape[0]

    # 批量SVD计算
    _, singular, _ = torch.linalg.svd(matrix)
    eranKs = []
    for i in range(batch_size):
        # 当前批次的奇异值
        s = singular[i]
        # 过滤零奇异值
        s = s[s > 1e-9]

        if len(s) == 0:
            eranKs.append(torch.tensor(0.0))
            continue
        # 归一化
        p = s / torch.sum(s)
        # 计算熵和有效秩
        entropy = -torch.sum(p * torch.log(p))
        erank = torch.exp(entropy)
        eranKs.append(erank)

    result = torch.stack(eranKs).mean()
    return result


def get_log_singular(matrix: torch):
    _, singular, _ = torch.linalg.svd(matrix)
    singular = torch.log(singular)
    return singular.mean(dim=0)


def compute_kl_matrix(input_tensor):
    # 首先将每个视角的特征通过平均池化压缩到1维（形状变为：4, 8, 128）
    pooled_features = input_tensor.mean(dim=-2)  # 每个视角的原始特征
    # 计算KL散度矩阵：shape=(8, 4, 4)
    # 我们希望计算 (视角1, 视角2), (视角1, 视角3), ..., (视角3, 视角4) 的KL散度
    # 使用广播机制计算所有视角间的KL散度
    # 扩展维度使其可以进行广播计算：shape=(8, 4, 128) 和 shape=(8, 4, 128)
    pooled_features_expanded = pooled_features.unsqueeze(0)  # 扩展维度至 (1, 4, 8, 128)
    pooled_features_expanded_T = pooled_features.unsqueeze(1)  # 扩展维度至 (4, 1, 8, 128)

    # 计算KL散度
    # 扩展后的两个视角特征张量分别是 (1, 4, 8, 128) 和 (4, 1, 8, 128)
    kl_values = kl_divergence(pooled_features_expanded, pooled_features_expanded_T)  # 计算KL散度
    # 预期输出 (8, 4, 4)
    return kl_values.permute(2, 0, 1)


def get_max_score_index(scores):
    indices = torch.argmax(scores.triu(diagonal=1).flatten(-2, -1), dim=1)
    view_1, view_2 = torch.unravel_index(indices, (4, 4))

    return view_1.tolist(), view_2.tolist()


def get_min_score_index(scores):
    indices = torch.argmin(scores.triu(diagonal=1).flatten(-2, -1), dim=1)
    view_1, view_2 = torch.unravel_index(indices, (4, 4))

    return view_1.tolist(), view_2.tolist()


def ssim_matrix(views, C1=1e-5, C2=1e-5):
    """
    计算多个视角间的 SSIM 相似度矩阵 (4, 64, 49, 128) -> (4, 4)

    Args:
        views: (4, 64, 49, 128) 视角张量
        C1, C2: SSIM 中的稳定常数

    Returns:
        ssim_scores: (4, 4) 的视角 SSIM 矩阵
    """
    V, B, T, D = views.shape  # V=4, B=64, T=49, D=128

    # 计算均值 (V, B, T, 1)
    mu = views.mean(dim=-1, keepdim=True)  # (4, 64, 49, 1)

    # 计算方差 (V, B, T, 1)
    sigma_sq = ((views - mu) ** 2).mean(dim=-1, keepdim=True)  # (4, 64, 49, 1)

    # 计算协方差 (V, V, B, T)
    views_centered = views - mu  # 去均值
    sigma_xy = torch.einsum('vbtf,ubtf->vubt', views_centered, views_centered) / D  # (4, 4, 64, 49)

    # 计算 SSIM 分子
    mu_x = mu.unsqueeze(1).squeeze(-1)  # (V, 1, B, T, 1)
    mu_y = mu.unsqueeze(0).squeeze(-1)  # (1, V, B, T, 1)
    numerator = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)  # (V, V, B, T)

    # 计算 SSIM 分母
    mu_x_sq = mu_x ** 2
    mu_y_sq = mu_y ** 2
    denominator = (mu_x_sq + mu_y_sq + C1) * (
            sigma_sq.squeeze(-1) + sigma_sq.unsqueeze(0).squeeze(-1) + C2)  # (V, V, B, T)

    # 计算最终 SSIM
    ssim_scores = (numerator / denominator).mean(dim=[-1])  # 对 batch、token 取均值 -> (V, V)

    return ssim_scores.permute(2, 0, 1)
