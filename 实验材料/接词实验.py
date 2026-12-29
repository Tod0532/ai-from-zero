"""《从零读懂 AI》第 23 章。直接运行即可。不会联网或读取其他文件。"""
from collections import Counter, defaultdict

lines = [
    "观星 还有 两 席",
    "观星 还有 两 席",
    "观星 还有 一 席",
    "签名本 还有 一 本",
    "签名本 还有 一 本",
    "签名本 还有 三 本",
]
end = "〈结束〉"


def learn(sentences, width):
    if width < 1:
        raise ValueError("窗口长度至少为 1")
    table = defaultdict(Counter)
    for line in sentences:
        words = line.split() + [end]
        for i in range(width, len(words)):
            key = tuple(words[i-width:i])
            table[key][words[i]] += 1
    return table


def complete(start, table, width):
    words = start.split()
    for _ in range(8):
        key = tuple(words[-width:])
        counts = table.get(key)
        if not counts:
            return "".join(words) + "〔没有记录〕"
        word = counts.most_common(1)[0][0]
        if word == end:
            return "".join(words)
        words.append(word)
    return "".join(words) + "〔到达步数上限〕"


if __name__ == "__main__":
    for width in (1, 2, 3):
        table = learn(lines, width)
        print("窗口", width)
        for start in ["观星 还有", "签名本 还有", "观星 还有 一", "摄影 还有"]:
            key = tuple(start.split()[-width:])
            counts = table.get(key, {})
            print(start, dict(counts), "→", complete(start, table, width))
