"""第 45 章。默认演示固定回包。只有加 --live 才向本机 Ollama 请求推理。"""
import json
import argparse
import http.client
from 馆务检索 import retrieve, prompt

Q = "折叠车如何寄存，什么时候停止办理？"
SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["answer", "unknown"]},
        "sources": {"type": "array", "items": {"type": "string"}}
    },
    "required": ["status", "sources"], "additionalProperties": False
}


def ask(question, rows, model="gemma4:e2b", port=11434):
    instruction = ("只输出符合指定 JSON 格式的对象。若给定资料足够覆盖全部问题，"
                   "status 为 answer，sources 为所需的资料编号数组，编号不加方括号。"
                   "否则 status 为 unknown，sources 为空数组。不要写回答正文。")
    body = {"model": model, "messages": [
                {"role": "system", "content": instruction},
                {"role": "user", "content": prompt(question, rows).split("\n", 1)[1]}],
            "format": SCHEMA, "stream": False,
            "options": {"temperature": 0}}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        conn.request("POST", "/api/chat", json.dumps(body, ensure_ascii=False).encode("utf-8"),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("接口状态码 " + str(response.status) + "，请检查服务和模型名称。")
        data = json.loads(response.read())
        if data.get("done") is not True:
            raise ValueError("未收到完整响应")
        return json.loads(data["message"]["content"])
    finally:
        conn.close()


def validate(obj, rows):
    if type(obj) is not dict or set(obj) != {"status", "sources"}:
        raise ValueError("字段错误")
    ids = obj["sources"]
    if type(ids) is not list or any(type(x) is not str for x in ids):
        raise ValueError("资料编号格式错误")
    if obj["status"] == "unknown" and ids == []:
        return "资料不足，请向工作人员核实。"
    if obj["status"] != "answer" or not ids or len(ids) != len(set(ids)):
        raise ValueError("状态与引用不一致")
    lookup = {r[1]: r[2] for r in rows}
    if any(k not in lookup for k in ids):
        raise ValueError("引用了候选以外的资料")
    return "待复核原文（仍需确认回答了全部问题）\n" + "\n".join(
        "[" + k + "] " + lookup[k] for k in ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="使用本机 Ollama")
    parser.add_argument("--question", default=Q, help="仅在 --live 下更换问题")
    args = parser.parse_args()
    if not args.live and args.question != Q:
        parser.error("演示回包只用于书中的固定问题。自选问题请用馆务检索.py 或本程序的 --live 模式。")
    hits = retrieve(args.question)
    print("问题", args.question)
    if not hits:
        print("没有候选资料，停止调用。")
    elif args.live:
        try:
            print(validate(ask(args.question, hits), hits))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, http.client.HTTPException) as e:
            print("未能取得有效结果，请检查本机服务和输出格式。", e)
    else:
        print("离线演示，用固定测试数据，未调用任何模型。")
        for fixture in ({"status":"answer","sources":["B","D"]},
                        {"status":"unknown","sources":[]},
                        {"status":"answer","sources":["E"]}):
            print(json.dumps(fixture))
            try:
                print(validate(fixture, hits))
            except ValueError as e:
                print("已拦截", e)
