"""第 3 章的参数更新与留出检验。只用 Python 3 标准库。"""
training = [(1, 7), (1, 9), (2, 15), (2, 17)]
held_out = [(1, 6), (2, 18)]


def mse(samples, w):
    """x 按十人计，y 是实际到场人数。"""
    return sum((w*x-y)**2 for x, y in samples) / len(samples)


def gradient(samples, w):
    return sum(2*(w*x-y)*x for x, y in samples) / len(samples)


def train(rate, steps, w=4):
    for step in range(steps+1):
        print(f"第 {step} 步  w={w:.5f}  训练误差={mse(training, w):.5f}")
        if step < steps:
            w = w - rate * gradient(training, w)
    return w


if __name__ == "__main__":
    for rate in [0.1, 0.2, 0.4, 0.5]:
        print(f"\n学习率 {rate}")
        train(rate, 5)
    # 先在训练数据上确定 w=8，再检查两条留出记录。
    print("\nw=8 的训练误差", mse(training, 8))
    print("w=8 的留出误差", mse(held_out, 8))
    assert mse(training, 8) == 1
    assert gradient(training, 4) == -20
    assert mse(held_out, 8) == 4
