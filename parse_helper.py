"""共享：从 LangChain 解析异常里捞回模型已给出的裸答案。

背景：小模型（GLM-Flash）在长 Observation 后常漏写 Final Answer: 前缀，
LangChain 判为格式错误。若用 handle_parsing_errors=回调 把答案塞回 Observation，
模型会再输出裸文本 → 再解析失败 → 无限循环（刷屏到 iteration limit）。

正确做法：initialize_agent(handle_parsing_errors=False) 让异常抛出，
调用方捕获后用本模块把答案捞回来「直接返回」，不再塞回循环。
"""
import re


def looks_like_react_trace(text):
    """判断一段输出是不是半截 ReAct 思考链（模型漏写 Final Answer 时的产物）。

    正常答案一定不含这些行首标签；命中说明模型把 internal 步骤吐了出来，
    不能当答案返回给用户，调用方应重试。
    """
    if not isinstance(text, str):
        return False
    for line in text.splitlines():
        if re.match(r"^\s*(Thought|Action|Action Input|Observation)\s*:", line):
            return True
    return False


def recover_answer(exc):
    """异常里能捞到答案就返回干净字符串，否则返回 None。

    顺序很关键：必须先剥反引号/代码块，再检测思考链。带反引号的半截思考链
    （如 `Thought: get_current_time）在剥之前匹配不到行首标签，最容易漏出去。
    """
    text = str(exc)
    m = re.search(r"Could not parse LLM output:\s*(.*?)(?:`\s*$|For troubleshooting|$)", text, re.S)
    if not m:
        return None
    answer = m.group(1).strip()
    if answer.startswith("```"):
        answer = re.sub(r"^```[a-zA-Z]*\s*", "", answer)
        answer = re.sub(r"\s*```$", "", answer).strip()
    # 循环剥首尾反引号：模型可能包 1/2/3 个（代码块残留），按数量猜不准，循环剥最稳。
    answer = answer.strip()
    while answer.startswith("`") or answer.endswith("`"):
        answer = answer.lstrip("`").rstrip("`").strip()
    # 剥完反引号后再判断：带反引号的思考链到这里才现形。
    # 只要出现 AI:，就取它后面的内容当答案（无论前面有没有思考链）；
    # 没有 AI: 且整段是思考链，才判为「没捞到」，让调用方退避重试。
    m2 = re.search(r"\bAI:\s*(.*)", answer, re.S)
    if m2:
        candidate = m2.group(1).strip()
        if looks_like_react_trace(candidate):
            return None
        answer = candidate
    elif looks_like_react_trace(answer):
        return None
    # 兜底清掉残留的 ReAct 行（Action Input 放前面，避免被 Action 抢匹配）
    answer = re.sub(r"^\s*(?:Thought|Action Input|Action|Observation)\s*:.*$", "", answer, flags=re.M).strip()
    if looks_like_react_trace(answer):
        return None
    # 以冒号开头的残片（如 ": get_current_time"）也是垃圾，不要当答案
    if answer.startswith(":"):
        return None
    # 不能设长度门槛——"2""是""不知道"这类短答案也是合法答案。
    # 垃圾残片（ReAct 行、反引号、冒号开头）已在上面逐一排除，这里的空串才真是没捞到。
    return answer if answer else None
