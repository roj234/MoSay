import numpy as np

# 配置参数（对应原代码中的 params）
CONFIG = {
    'ppl_scale': 15.0,  # 困惑度缩放系数
}

def colorize_token(probs, selected_token_id, mode='probability'):
    """
    输入:
    - probs: np.array (float[vocab_size]), 已经过 softmax 的概率分布
    - selected_token_id: int, 当前选中的 token 索引
    - mode: 'probability' (绿-黄-红) 或 'perplexity' (红白色阶)

    返回: 6位十六进制颜色字符串 (例如 'ffa500')
    """

    # 1. 计算当前 token 的概率
    prob = float(probs[selected_token_id])

    if mode == 'probability':
        # 概率颜色缩放逻辑 (绿-黄-红)
        return _probability_color_scale(prob)

    elif mode == 'perplexity':
        # 2. 计算熵和困惑度 (Perplexity)
        # 过滤掉 0 以避免 log(0) 错误
        nonzero_probs = probs[probs > 0]
        entropy = -np.sum(nonzero_probs * np.log(nonzero_probs))
        perplexity = float(np.exp(entropy))

        # 困惑度颜色缩放逻辑
        return _perplexity_color_scale(perplexity)

    return "ffffff"

def _probability_color_scale(prob, bv='00'):
    """
    概率色阶：0.0(红) -> 0.5(黄) -> 1.0(绿)
    """
    if prob <= 0.5:
        # 红位固定为 ff，绿位从 00 渐变到 ff
        rv = 'ff'
        gv = hex(int(255 * prob * 2))[2:].zfill(2)
    else:
        # 绿位固定为 ff，红位从 ff 渐变到 00
        rv = hex(int(255 - 255 * (prob - 0.5) * 2))[2:].zfill(2)
        gv = 'ff'

    return (rv + gv + bv)[:6]

def _perplexity_color_scale(ppl, invert=255.0):
    """
    困惑度色阶：数值越大，红色越淡（趋于白色）
    注意：原逻辑是 PPL 越大红色越少。
    """
    # 核心计算逻辑，确保在 0-255 之间
    val_int = max(int(invert - CONFIG['ppl_scale'] * (ppl - 1.0)), 0)
    value = hex(val_int)[2:].zfill(2)

    # 根据原代码逻辑组合成颜色字符串 (ff + color + color)
    return 'ff' + value + value

# --- 使用示例 ---
if __name__ == "__main__":
    # 模拟一个 vocab_size 为 10 的分布
    mock_probs = np.array([0.1, 0.5, 0.05, 0.05, 0.1, 0.05, 0.05, 0.05, 0.02, 0.03])
    chosen_id = 1  # 选择了概率为 0.5 的那个 token

    prob_color = colorize_token(mock_probs, chosen_id, mode='probability')
    ppl_color = colorize_token(mock_probs, chosen_id, mode='perplexity')

    print(f"Token ID: {chosen_id}")
    print(f"基于概率的颜色: #{prob_color}")
    print(f"基于困惑度的颜色: #{ppl_color}")