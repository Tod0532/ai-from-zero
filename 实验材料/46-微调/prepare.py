import json
from pathlib import Path

root = Path("mail")
root.mkdir(exist_ok=True)
train = [
    ("我带两本完好纸质书", "A"),
    ("只有一本缺页的书", "A"),
    ("旧杂志能换吗", "A"),
    ("我带点书来行吗", "B"),
    ("有两本，书况还没看", "B"),
    ("我们合计五本，没分好", "B"),
    ("我需要无障碍入口", "C"),
    ("大门被临时封了", "C"),
    ("今天入口又改了吗", "C"),
]
valid = [("三本完整纸质小说", "A"),
         ("一袋旧书没数过，符合要求吗", "B"),
         ("台阶这里轮椅过不去", "C")]
test = [("一人四本完整纸质书", "A"),
        ("我的书不知道有没有缺页", "B"),
        ("门口施工，需要绕路吗", "C")]

prefix = "来信分类。直接答A，追问B，转现场C。只写字母。"
def write(name, rows):
    path = root / (name + ".jsonl")
    with path.open("w", encoding="utf-8") as f:
        for text, label in rows:
            question = prefix + text
            row = {"messages": [
                {"role": "user", "content": question},
                {"role": "assistant", "content": label},
            ]}
            print(json.dumps(row, ensure_ascii=False), file=f)

write("train", train)
write("valid", valid)
write("test", test)
