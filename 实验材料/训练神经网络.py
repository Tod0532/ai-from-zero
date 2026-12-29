"""《从零读懂 AI》第 43 章
只用 Python 3 标准库训练一个有 9 个参数的神经网络。无需联网或下载数据。

    python3 训练神经网络.py
    python3 训练神经网络.py --rate 0.01
    python3 训练神经网络.py --zero
    python3 训练神经网络.py --holdout

通过 IDLE 运行时，可以在下面更改四项默认设置，保存后按 F5。
"""

import argparse
import math

# 每次启动都从这些设置重新训练，不会在磁盘上保存模型。
STEPS = 2000
RATE = 2.0
ZERO = False
HOLDOUT = False

# 四条记录依次是（设备甲，设备乙，需要核查）。网络只能读前两列。
DATA = [(0, 0, 0), (1, 0, 1), (0, 1, 1), (1, 1, 0)]
# 每组都是两个输入权重和一个偏置。固定小数是为了方便读者复算。
INITIAL = [0.5, -0.3, 0.1, -0.4, 0.7, -0.2, 0.6, 0.4, 0.0]


def sigmoid(z):
    """S 形曲线。两种等价写法都使 exp 的输入小于等于 0。"""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    t = math.exp(z)
    return t / (1.0 + t)


def forward(params, a, b):
    """按顺序计算两个隐藏单元、输出层原始分数和预测概率。"""
    w1, w2, c1, w3, w4, c2, v1, v2, d = params
    h1 = sigmoid(w1 * a + w2 * b + c1)
    h2 = sigmoid(w3 * a + w4 * b + c2)
    z = v1 * h1 + v2 * h2 + d
    p = sigmoid(z)
    return h1, h2, z, p


def loss_and_grad(params, rows):
    """一次性算出这批记录的平均交叉熵和 9 个梯度，不更改参数。"""
    total = 0.0
    grad = [0.0] * 9
    v1, v2 = params[6:8]
    for a, b, y in rows:
        h1, h2, z, p = forward(params, a, b)

        # y 为 1 时等于 -log(p)，y 为 0 时等于 -log(1-p)。
        # 直接使用 z，避免对四舍五入到 0 的概率取对数。
        total += max(z, 0.0) - y * z + math.log1p(math.exp(-abs(z)))

        # 沿三条计算路径往回走。e、u、v 分别是本条损失对输出层、
        # 隐藏单元一和隐藏单元二的原始分数的变化率。
        e = p - y
        u = e * v1 * h1 * (1 - h1)
        v = e * v2 * h2 * (1 - h2)
        one = [u * a, u * b, u, v * a, v * b, v, e * h1, e * h2, e]
        for i in range(9):
            grad[i] += one[i]

    n = len(rows)
    return total / n, [g / n for g in grad]


def check_gradient(params, rows):
    """把每个参数分别向左右挪一点，再用两边的损失估计坡度。"""
    _, grad = loss_and_grad(params, rows)
    step = 0.00001
    errors = []
    for i in range(9):
        left = params.copy()
        right = params.copy()
        left[i] -= step
        right[i] += step
        low, _ = loss_and_grad(left, rows)
        high, _ = loss_and_grad(right, rows)
        estimate = (high - low) / (2 * step)
        errors.append(abs(estimate - grad[i]))
    return max(errors)


def train(steps=STEPS, rate=RATE, zero=ZERO, holdout=HOLDOUT):
    rows = DATA[:-1] if holdout else DATA
    params = [0.0] * 9 if zero else INITIAL.copy()
    print(f"训练样本 {len(rows)} 条，学习率 {rate:g}，更新 {steps} 步")
    error = check_gradient(params, rows)
    print(f"初始梯度核对，最大绝对差 {error:.3g}")
    if not math.isfinite(error) or error > 1e-6:
        raise ArithmeticError("请检查反向传播公式及参数顺序。")
    print("更新步数    平均损失    训练集答对")
    for step in range(steps + 1):
        loss, grad = loss_and_grad(params, rows)
        if not math.isfinite(loss):
            raise ArithmeticError("损失超出了数值范围，请检查学习率。")
        if step in (0, 1, 10, 100, 250, 500, 1000, steps):
            count = sum(int(forward(params, a, b)[3] >= 0.5) == y
                        for a, b, y in rows)
            print(f"{step:8d}    {loss:.6f}    {count}/{len(rows)}")
        if step == steps:
            break
        # 先算完所有梯度，再用旧参数同时更新九项。
        params = [w - rate * g for w, g in zip(params, grad)]

    print("两个输入    隐藏一    隐藏二    核查概率   预测   目标")
    for a, b, y in DATA:
        h1, h2, _, p = forward(params, a, b)
        note = "  留出样本" if (a, b, y) not in rows else ""
        print(f"({a}, {b})      {h1:.4f}    {h2:.4f}    {p:.4f}     "
              f"{int(p >= 0.5)}      {y}{note}")
    print("最终参数（依次为隐藏一、隐藏二、输出层）")
    for i in (0, 3, 6):
        print("  ".join(f"{w:10.6f}" for w in params[i:i + 3]))
    return params


def main():
    parser = argparse.ArgumentParser(description="第 43 章 · 训练一个九参数异或网络")
    parser.add_argument("--steps", type=int, default=STEPS, help="更新步数，默认 2000")
    parser.add_argument("--rate", type=float, default=RATE, help="学习率，默认 2")
    parser.add_argument("--zero", action="store_true", default=ZERO, help="用全零初值")
    parser.add_argument("--holdout", action="store_true", default=HOLDOUT,
                        help="把最后一条记录留到训练结束后再检查")
    args = parser.parse_args()
    if args.steps < 0 or not math.isfinite(args.rate) or args.rate <= 0:
        parser.error("步数须为非负整数，学习率须为有限正数。")
    train(args.steps, args.rate, args.zero, args.holdout)


if __name__ == "__main__":
    main()
