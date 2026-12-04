"""共享：从 LangChain 解析异常里捞回模型已给出的裸答案。

背景：小模型（GLM-Flash）在长 Observation 后常漏写 Final Answer: 前缀，
LangChain 判为格式错误。若用 handle_parsing_errors=回调 把答案塞回 Observation，
模型会再输出裸文本 → 再解析失败 → 无限循环（刷屏到 iteration limit）。

正确做法：initialize_agent(handle_parsing_errors=False) 让异常抛出，
调用方捕获后用本模块把答案捞回来「直接返回」，不再塞回循环。
"""
import re


def recover_answer(exc):
    """异常里能捞到答案就返回干净字符串，否则返回 None。"""
    text = str(exc)
    m = re.search(r"Could not parse LLM output:\s*(.*?)(?:`\s*$|For troubleshooting|$)", text, re.S)
    if not m:
        return None
    answer = m.group(1).strip()
    if answer.startswith("```"):
        answer = re.sub(r"^```[a-zA-Z]*\s*", "", answer)
        answer = re.sub(r"\s*```$", "", answer).strip()
    m2 = re.search(r"AI:\s*(.*)", answer, re.S)
    if m2 and "Thought:" in answer:
        answer = m2.group(1).strip()
    answer = re.sub(r"^\s*(?:Thought|Action|Action Input|Observation):.*$", "", answer, flags=re.M).strip()
    # 循环剥首尾反引号：模型可能包 1/2/3 个（代码块残留），
    # 用正则按数量猜不准（前面的正则还会先吃掉一个），循环剥最稳。
    answer = answer.strip()
    while answer.startswith("`") or answer.endswith("`"):
        answer = answer.lstrip("`").rstrip("`").strip()
    return answer if len(answer) > 5 else None
