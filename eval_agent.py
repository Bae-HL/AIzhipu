"""Agent 回归评测：把每次修过的坑固化成断言，改完代码一键验证。

用法（在 D:/Desktop/AI 目录下）：
    "D:/Desktop/AI/agent_env/Scripts/python.exe" eval_agent.py           # 离线评测，37 条，秒级
    "D:/Desktop/AI/agent_env/Scripts/python.exe" eval_agent.py --e2e     # 加端到端，需密钥、可能限流

设计原则：
- 默认离线：不读密钥、不联网，只测纯函数与工具 schema，避免限流导致误报。
- 端到端可选：--e2e 才调智谱，验证"模型是否把城市名正确填进工具参数"。
- 时间断言不写死具体钟点：与 zoneinfo 实时计算值比对，允许 3 分钟误差。
- 失败即非零退出码，方便接 CI 或 bat。
"""
import re
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import location_util as L
from agent_core import build_tools

# Windows 终端中文输出兜底
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

RUN_E2E = "--e2e" in sys.argv
_results = []


def check(name, condition, detail=""):
    """记录一条断言结果。"""
    ok = bool(condition)
    _results.append((name, ok, detail))
    print(("  [PASS] " if ok else "  [FAIL] ") + name + (("  -> " + str(detail)) if not ok and detail else ""))


def parse_dt(text):
    """从工具返回的字符串里抠出 datetime，失败返回 None。"""
    m = re.search(r"(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2})", text)
    if not m:
        return None
    return datetime(*(int(x) for x in m.groups()))


def time_close(text, tz_name, tolerant_minutes=3):
    """验证文本里的时间与指定时区的当前时间接近（容忍跨分钟边界）。"""
    actual = parse_dt(text)
    if actual is None:
        return False, "时间格式无法解析: " + str(text)[:60]
    expected = datetime.now(ZoneInfo(tz_name)).replace(tzinfo=None)
    diff = abs((actual - expected).total_seconds())
    return diff <= tolerant_minutes * 60, "差 %.0f 秒" % diff


def section(title):
    print("\n== " + title + " ==")


# ---------- A. 脏参数清洗（6 条）----------
section("A. 脏参数清洗 clean_city")
check("A1 纯城市名", L.clean_city("纽约") == "纽约", L.clean_city("纽约"))
check("A2 代码块包裹", L.clean_city("```json\n纽约\n```") == "纽约", repr(L.clean_city("```json\n纽约\n```")))
check("A3 单引号包裹", L.clean_city("'东京'") == "东京", repr(L.clean_city("'东京'")))
check("A4 前缀『用户在』", L.clean_city("用户在伦敦") == "伦敦", L.clean_city("用户在伦敦"))
check("A5 前缀『位置：』", L.clean_city("位置：巴黎") == "巴黎", L.clean_city("位置：巴黎"))
check("A6 空白输入归零", L.clean_city("  ") == "", repr(L.clean_city("  ")))


# ---------- B. 时区解析（8 条）----------
section("B. 时区解析 local_time_text")
for label, city, tz_name in [
    ("B1", "纽约", "America/New_York"),
    ("B2", "东京", "Asia/Tokyo"),
    ("B3", "伦敦", "Europe/London"),
    ("B4", "巴黎", "Europe/Paris"),
    ("B5", "正定", "Asia/Shanghai"),
    ("B6", "Zhengding", "Asia/Shanghai"),
]:
    text, tz, exact = L.local_time_text(city)
    check(label + " " + city + " -> " + tz_name,
          tz == tz_name and exact, tz + "/exact=" + str(exact))

text, tz, exact = L.local_time_text("火星")
check("B7 未收录城市标注估算", (not exact) and "估算" in tz, tz)
text, tz, exact = L.local_time_text("")
check("B8 空城市回退北京时间", (not exact) and "UTC+8" in tz, tz)


# ---------- C. 工具函数正确性（6 条，不联网）----------
section("C. 时间工具函数")
tools = {t.name: t for t in build_tools({}, {}, {})}
check("C0 工具总数为 7", len(tools) == 7, len(tools))

out = tools["get_current_time"].invoke({"city": "纽约"})
ok, detail = time_close(out, "America/New_York")
check("C1 get_current_time 纽约用纽约时区", ok and "America/New_York" in out, detail + " | " + out[:50])

out = tools["get_current_time"].invoke({})
ok, detail = time_close(out, "Asia/Shanghai")
check("C2 get_current_time 留空用北京时间", ok and "当地时间" not in out, detail + " | " + out[:50])

out = tools["get_current_date"].invoke({"city": "东京"})
check("C3 get_current_date 东京带时区标注",
      "Asia/Tokyo" in out and re.search(r"星期[一二三四五六日]", out) is not None, out[:60])

out = tools["get_current_date"].invoke({})
check("C4 get_current_date 留空无时区标注", re.match(r"^\d{4}-\d{2}-\d{2} 星期", out) is not None, out[:60])

out = tools["get_current_time"].invoke({"city": "```\n伦敦\n```"})
check("C5 时间工具抗脏参数（代码块）", "Europe/London" in out, out[:60])

out = tools["calculator"].invoke({"expression": "365//7"})
check("C6 计算器 365//7=52", out.strip() == "52", out)


# ---------- D. 工具 schema（3 条，LangChain 能否看到 city 参数）----------
section("D. 工具 JSON Schema")
for label, name in [("D1", "get_current_time"), ("D2", "get_current_date")]:
    schema = tools[name].args
    check(label + " " + name + " 的 schema 含 city", "city" in schema, list(schema))

check("D3 get_user_location 的 schema 含 city", "city" in tools["get_user_location"].args,
      list(tools["get_user_location"].args))


# ---------- G. 思考链污染检测（3 条，离线）----------
section("G. 思考链检测 looks_like_react_trace")
from parse_helper import looks_like_react_trace as _trace_check
check("G1 半截 Thought 被识别", _trace_check("Thought: get_current_time"), "")
check("G2 多行 ReAct 片段被识别", _trace_check("Thought: 查时间\nAction: get_current_time\nAction Input: x"), "")
check("G3 正常答案不误判", not _trace_check("小策：东京现在17点26分，星期五。"), "")

from parse_helper import recover_answer as _recover
check("G4 带反引号的思考链被恢复函数拦下",
      _recover(ValueError("Could not parse LLM output: `Thought: get_current_time")) is None, "")
check("G5 三反引号思考链残片被拦下",
      _recover(ValueError("Could not parse LLM output: ```Thought: get_current_time```")) is None, "")
_g6 = _recover(ValueError("Could not parse LLM output: Thought: 查时间\nAction: get_current_time\nAI: 小策：东京现在17点26分"))
check("G6 思考链后的 AI 真答案能捞回", _g6 == "小策：东京现在17点26分", _g6)
check("G7 正常答案恢复不误判",
      _recover(ValueError("Could not parse LLM output: 小策：东京现在17点26分，星期五。")) == "小策：东京现在17点26分，星期五。", "")
_g8 = _recover(ValueError("Could not parse LLM output: AI: 2"))
check("G8 短答案不被长度门槛误杀", _g8 == "2", _g8)
_g9 = _recover(ValueError("Could not parse LLM output: Thought: 用户问1+1\nAction: calculator\nAI: 2"))
check("G9 思考链后的短答案能捞回", _g9 == "2", _g9)


# ---------- F. 图片分析模块（4 条，离线校验部分）----------
section("F. 图片分析 vision_util")
try:
    import io
    import vision_util
    from PIL import Image, ImageDraw

    check("F1 视觉模型锁定 glm-4v-flash", vision_util.VISION_MODEL == "glm-4v-flash", vision_util.VISION_MODEL)
    ans, err = vision_util.analyze_image(b"")
    check("F2 空图片被拦下", ans is None and err is not None, err)

    img = Image.new("RGB", (200, 100), "white")
    draw = ImageDraw.Draw(img)
    draw.ellipse([10, 10, 90, 90], fill="red")
    draw.rectangle([110, 10, 190, 90], fill="blue")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    # base64 data URL 的构造在 analyze_image 内部；这里只验证图片本身可序列化
    check("F3 测试图可序列化为 PNG", buf.getvalue().startswith(b"\x89PNG"), len(buf.getvalue()))

    oversized = b"x" * (vision_util.MAX_BYTES + 1)
    ans, err = vision_util.analyze_image(oversized)
    check("F4 超 15MB 图片被拦下", ans is None and "15MB" in str(err), str(err)[:40])
except Exception as e:
    check("F0 图片分析模块导入", False, type(e).__name__ + ": " + str(e)[:100])


# ---------- E. 端到端（可选，3 条）----------
if RUN_E2E:
    section("E. 端到端（调用智谱，可能限流）")
    try:
        from agent_core import AgentSession
        for label, question, tz_name in [
            ("E1", "纽约现在几点？", "America/New_York"),
            ("E2", "东京现在几点？", "Asia/Tokyo"),
        ]:
            try:
                s = AgentSession()
                ans = s.ask(question)
                expected_hour = datetime.now(ZoneInfo(tz_name)).hour
                polluted = _trace_check(ans)
                hit = ans is not None and not polluted and (
                    str(expected_hour) in ans or str(expected_hour).zfill(2) in ans)
                detail = ("思考链污染: " if polluted else "") + (ans or "None")[:80]
                check(label + " 端到端 " + question, hit, detail)
            except Exception as e:
                check(label + " 端到端 " + question, False, type(e).__name__ + ": " + str(e)[:80])

        try:
            s = AgentSession()
            loc = tools["get_user_location"].invoke({"city": "正定"})
            check("E3 位置工具返回时间+天气", "当地时间" in loc and "天气" in loc, loc[:80].replace("\n", " | "))
        except Exception as e:
            check("E3 位置工具返回时间+天气", False, type(e).__name__ + ": " + str(e)[:80])
    except Exception as e:
        check("E0 端到端前置（密钥/AgentSession）", False, type(e).__name__ + ": " + str(e)[:100])
else:
    print("\n== E. 端到端已跳过（加 --e2e 开启，需密钥且可能限流） ==")


# ---------- 汇总 ----------
total = len(_results)
passed = sum(1 for _, ok, _ in _results if ok)
failed = total - passed
print("\n" + "=" * 46)
print("评测结果: %d/%d 通过 (%.1f%%)" % (passed, total, 100.0 * passed / total if total else 0))
if failed:
    print("失败项:")
    for name, ok, detail in _results:
        if not ok:
            print("  - " + name + "  " + str(detail))
print("=" * 46)
sys.exit(1 if failed else 0)
