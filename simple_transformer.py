import numpy as np


def simple_self_attention(X, W_Q, W_K, W_V):
    """
    X: 输入矩阵 [batch_size, seq_len, input_dim] (这里简化为 [seq_len, dim])
    W_Q, W_K, W_V: 权重矩阵
    """

    # 1. 线性变换：生成 Q, K, V
    # 公式: Q = X * W_Q, K = X * W_K, V = X * W_V
    Q = np.dot(X, W_Q)
    K = np.dot(X, W_K)
    V = np.dot(X, W_V)

    print(f"1. 生成 Q, K, V 矩阵 (形状: {Q.shape})")

    # 2. 计算注意力分数 (Attention Scores)
    # 公式: Scores = Q * K.T (查询向量与键向量的点积)
    # 这步是为了算出：每个词和其他词的相关性有多大
    scores = np.dot(Q, K.T)

    # 3. 缩放 (Scaling)
    # 公式: Scores = Scores / sqrt(d_k)
    # d_k 是向量维度，防止点积结果过大导致梯度消失
    d_k = K.shape[1]
    scaled_scores = scores / np.sqrt(d_k)

    # 4. Softmax 归一化
    # 公式: Attention_Weights = softmax(Scaled_Scores)
    # 将分数转化为概率分布（和为1）
    # axis=1 表示对每一行进行 softmax
    exp_scores = np.exp(scaled_scores - np.max(scaled_scores, axis=1, keepdims=True))  # 减max是为了数值稳定
    attention_weights = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    print(f"2. 计算出注意力权重:\n{np.round(attention_weights, 2)}")

    # 5. 加权求和得到输出
    # 公式: Output = Attention_Weights * V
    # 根据权重提取 Value 中的信息
    output = np.dot(attention_weights, V)

    return output


# ==========================================
# 模拟数据运行
# ==========================================

np.random.seed(42)

# 假设输入一句话包含 2 个词 (如: "I", "Love")
# 每个词用 4 维向量表示
seq_len = 2
dim = 4

# 输入矩阵 X
X = np.random.rand(seq_len, dim)

# 初始化三个权重矩阵 (在真实模型中，这些是训练出来的参数)
W_Q = np.random.rand(dim, dim)
W_K = np.random.rand(dim, dim)
W_V = np.random.rand(dim, dim)

print("输入 X:\n", np.round(X, 2))
print("-" * 30)

# 运行 Attention
output = simple_self_attention(X, W_Q, W_K, W_V)

print("-" * 30)
print("最终输出 (Context Vectors):\n", np.round(output, 2))