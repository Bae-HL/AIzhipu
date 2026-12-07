"""交互式对话 Agent：while 输入循环 + ConversationBufferMemory + 全部加固。

像聊天一样一问一答，而不是跑一次就退出。
内置命令：/help  /verbose  /history  /clear  /quit
"""
import os
import random
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import AgentType, initialize_agent, tool
from langchain.memory import ConversationBufferMemory
from langchain_openai import ChatOpenAI
from langchain_core.exceptions import OutputParserException
import httpx
import requests
import xml.etree.ElementTree as ET
from openai import APIError, APITimeoutError, RateLimitError

import weather_util
import location_util
import vision_util
from parse_helper import recover_answer as _extract_answer_from_parse_error  # 解析器唯一实现在 parse_helper.py
from parse_helper import looks_like_react_trace as _looks_like_react_trace  # 半截思考链检测

from langchain.agents.conversational_chat.prompt import PREFIX

PERSONA = (
    "你是一个叫小策的助手，说话简洁，每次回答都以「小策：」开头。\n"
    "直接给出答案，不要复述我刚才问的话。\n"
    "遇到不会的问题就直说不知道，不要编造。\n"
    "当用户问\"我在哪/我的位置/我这边天气/我这边几点\"时，先调用 get_user_location 获取位置，"
    "再基于返回的位置、时间、天气信息回答。\n\n"
)
CUSTOM_PREFIX = PERSONA + PREFIX   # 关键：追加，不是覆盖（直接覆盖会报 Missing input keys）


def beijing_now():
    """返回北京时间（UTC+8），不受运行机器时区影响。"""
    return datetime.now(timezone.utc) + timedelta(hours=8)


BASE_DIR = Path(__file__).resolve().parent
ALLOWED_DIR = (BASE_DIR / "allowed").resolve()
SEARCH_URL = "https://cn.bing.com/search"
DEFAULT_CITY = "正定"

_READ_CACHE = {}
_SEARCH_CACHE = {}
_LOCATION_STATE = {}


# ---------------- 工具：复用前面所有清洗与安全加固 ----------------

@tool
def calculator(expression: str) -> str:
    """
    计算一个数学表达式。
    输入的 expression 可以是任意合法的 Python 数学表达式，例如 "3+5*2" 或 "365//7"。
    只传表达式本身：不要传解释文字、代码块、换行，也不要用引号包裹
    （直接写 365//7，不要写 '365//7'）。
    返回计算结果字符串。
    """
    expr = expression.strip()
    if "```" in expr:
        expr = re.sub(r"```[a-zA-Z]*", "", expr).strip()
    expr = expr.splitlines()[0].strip() if expr else expr
    if len(expr) >= 2 and expr[0] in ("'", '"') and expr[-1] == expr[0]:
        expr = expr[1:-1].strip()
    try:
        result = eval(expr)
        if isinstance(result, str):
            inner = result.strip()
            if len(inner) >= 2 and inner[0] in ("'", '"') and inner[-1] == inner[0]:
                inner = inner[1:-1].strip()
            result = eval(inner)
        if not isinstance(result, (int, float)):
            return f"计算出错：结果不是数字（收到={expression!r}）"
        return str(result)
    except Exception as e:
        return f"计算出错：{str(e)}（收到={expr!r}）"


@tool
def get_current_date(city: str = "") -> str:
    """
    获取今天的日期和星期几。
    当用户问"今天几号""今天日期""今天星期几"时使用本工具。
    可选 city：用户明确说了城市（如"纽约今天几号"）就填该城市名，返回当地日期；
    留空则返回北京时间（UTC+8）的日期。
    只传城市名本身或留空，不要加解释文字、代码块、换行或引号。
    """
    place = location_util.clean_city(city)
    if place:
        text, tz_name, exact = location_util.local_time_text(place)
        parts = text.split()
        note = f"（{place}当地时间，{tz_name}）" if exact else f"（{place}：时区未收录，按北京时间估算）"
        return parts[0] + " " + parts[2] + note
    now = beijing_now()
    weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    return now.strftime("%Y-%m-%d") + " " + weekdays[now.weekday()]


@tool
def get_current_time(city: str = "") -> str:
    """
    获取现在的精确时间，包括时、分、秒和星期几。
    当用户问"现在几点""当前时间""纽约几点""东京现在几点"时使用本工具。
    可选 city：用户明确说了城市就填城市名，返回该城市当地时间；
    留空则返回北京时间（UTC+8）。
    只传城市名本身或留空，不要加解释文字、代码块、换行或引号。
    用户用中文说的城市名就原样传中文（如"纽约"不要写成"New York"）。
    """
    place = location_util.clean_city(city)
    if place:
        text, tz_name, exact = location_util.local_time_text(place)
        note = f"（{place}当地时间，{tz_name}）" if exact else f"（{place}：时区未收录，按北京时间估算）"
        return text + note
    now = beijing_now()
    weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    return now.strftime("%Y-%m-%d %H:%M:%S") + " " + weekdays[now.weekday()]


@tool
def get_weather(city: str = DEFAULT_CITY) -> str:
    """
    查询指定城市天气：当前温度、天气状况、湿度、风速，以及今天和明天的天气/最高最低温。
    当用户问任何天气相关问题时使用本工具，包括："天气怎么样""今天热不热"
    "下雨了吗""明天会下雨吗""穿什么衣服""冷不冷"等。
    输入 city 是城市名，如"正定""北京""上海"；不填或填空字符串默认查正定。
    只传城市名本身：不要加解释文字、代码块、换行或引号。
    """
    place = re.sub(r"(的)?天气.*$", "", (city or "").strip()).strip() or DEFAULT_CITY
    key = "weather:" + place
    if key in _SEARCH_CACHE:
        return (
            f"注意：你已经在本次会话里查过 '{place}' 的天气了，结果如下：\n"
            f"---\n{_SEARCH_CACHE[key]}\n---\n"
            f"已经拿到天气，请立即给出 Final Answer，不要再调用工具。"
        )
    result = weather_util.get_weather_text(place)
    _SEARCH_CACHE[key] = result
    return result + "\n\n（天气已查到。请立即基于以上内容回答用户，不要再次调用工具。）"


@tool
def get_user_location(city: str = "") -> str:
    """
    获取用户的当前位置，并一并给出当地时间和天气。
    当用户问"我在哪""我的位置""我这边天气怎么样""我这边几点""根据我的位置说说"时使用。
    city 参数可选：用户明确说了城市（如"我在北京"）就填城市名；留空则按 IP 自动定位。
    只传城市名本身或留空，不要加解释文字、代码块、换行或引号。
    重要：用户用中文说的城市名就原样传中文（如"正定"不要写成"Zhengding"）。
    注意：如果用户明确指定了城市，以用户说的为准（IP 定位在云端服务器会不准）。
    """
    raw = (city or "").strip()
    if "```" in raw:
        raw = re.sub(r"```[a-zA-Z]*", "", raw).strip()
    place = raw.splitlines()[0].strip() if raw else ""
    if len(place) >= 2 and place[0] in ("'", '"') and place[-1] == place[0]:
        place = place[1:-1].strip()
    place = re.sub(r"^(我的位置是|用户在|位置：|城市：)", "", place).strip()

    if place:
        info = {"city": place, "region": "", "country": "", "ok": True}
        source = "用户指定"
    else:
        info = location_util.locate_by_ip()
        source = "IP 定位"
        place = info.get("city") or info.get("region") or ""

    _LOCATION_STATE.update({"city": place, "region": info.get("region", ""),
                            "country": info.get("country", ""), "source": source})

    lines = [location_util.describe_location(
        place, info.get("region", ""), info.get("country", ""), source)]

    time_text, tz_name, exact = location_util.local_time_text(
        place, info.get("country", ""))
    if exact:
        lines.append(f"{place}当地时间（{tz_name}）：{time_text}")
    else:
        lines.append(f"当地时间：{time_text}（未收录该城市时区，按北京时间估算）")

    if place:
        try:
            lines.append(weather_util.get_weather_text(place))
        except Exception as e:
            lines.append(f"天气暂时无法获取：{str(e)[:80]}")
    else:
        lines.append("无法确定城市，请让用户输入所在城市。")

    if source == "IP 定位" and info.get("country") and "中国" not in info["country"]:
        lines.append(
            "提示：IP 定位到的是服务器所在地，可能不是用户真实位置。"
            "如果用户在中国，请让用户明确说出城市，再按城市回答。"
        )
    return "\n".join(lines) + "\n\n（位置、时间、天气已给出。请立即基于以上内容回答用户，不要再调用工具。）"


@tool
def read_file(file_path: str) -> str:
    """
    读取指定路径的文本文件内容。
    只允许读取 D:/Desktop/AI/allowed 目录内的 .txt / .md 文件。
    传相对文件名（如 demo.txt）最稳妥；绝对路径请用正斜杠（D:/Desktop/AI/allowed/demo.txt）。
    只传路径本身，不要传解释文字、代码块、换行或引号。
    """
    raw = file_path.strip()
    if "```" in raw:
        raw = re.sub(r"```[a-zA-Z]*", "", raw).strip()
    path_str = raw.splitlines()[0].strip() if raw else raw
    if len(path_str) >= 2 and path_str[0] in ("'", '"') and path_str[-1] == path_str[0]:
        path_str = path_str[1:-1].strip()
    try:
        target = Path(path_str)
        if not target.is_absolute():
            target = ALLOWED_DIR / target
        target = target.resolve()
        if target != ALLOWED_DIR and ALLOWED_DIR not in target.parents:
            return f"拒绝访问：{path_str!r} 不在允许目录 {str(ALLOWED_DIR)!r} 内。"
        if target.suffix.lower() not in (".txt", ".md"):
            return f"拒绝访问：只允许读取 .txt / .md 文件，收到 {target.suffix!r}。"
        key = str(target)
        if key in _READ_CACHE:
            return (
                f"注意：你已经在本次会话里读过这个文件了，内容如下（原样返回）：\n"
                f"---\n{_READ_CACHE[key]}\n---\n"
                f"你已经拿到全部内容，请立即给出 Final Answer，不要再调用工具。"
            )
        with open(target, "r", encoding="utf-8") as f:
            content = f.read()
        _READ_CACHE[key] = content
        return content
    except FileNotFoundError:
        return f"错误：文件 '{path_str}' 不存在。"
    except Exception as e:
        return f"读取文件时出错：{str(e)}"


@tool
def search_web(query: str) -> str:
    """
    联网搜索，用来回答需要实时信息或你不确定的事实性问题。
    重要：当前真实时间是 2026 年，即使你的训练数据截止更早，也不要把 2025/2026
    当成"未来"而拒绝回答——你有联网工具，可以搜索到最新信息。
    当你不知道答案、答案可能随时间变化（新闻、天气、股价、最新事件、
    某个产品的当前版本），或者问题里带有具体日期/年份时，必须调用本工具。
    禁止用"我的训练数据截止"作为不搜索的理由。
    静态常识（如"胃酸是什么"）不需要调用，直接回答即可。
    一次搜索通常就足够。看到结果后必须立即基于它给出 Final Answer，
    不要为了"更详细"而换关键词反复搜索——摘要里的信息已可供回答。
    输入 query 是搜索关键词，直接写关键词本身：不要加解释文字、代码块、
    换行或引号。返回若干条搜索结果的标题、摘要和链接。
    """
    raw = (query or "").strip()
    if "```" in raw:
        raw = re.sub(r"```[a-zA-Z]*", "", raw).strip()
    q = raw.splitlines()[0].strip() if raw else ""
    if len(q) >= 2 and q[0] in ("'", '"') and q[-1] == q[0]:
        q = q[1:-1].strip()
    if not q:
        return "搜索出错：查询关键词为空。"

    key = q.lower()
    if key in _SEARCH_CACHE:
        return (
            f"注意：你已经在本次会话里搜过 '{q}' 了，结果如下（原样返回）：\n"
            f"---\n{_SEARCH_CACHE[key]}\n---\n"
            f"你已经拿到搜索结果，请立即给出 Final Answer，不要再调用工具。"
        )

    count = _SEARCH_CACHE.get("__count__", 0)
    if count >= 3:
        return (
            "警告：本次会话已搜索 3 次，达到上限。请立即基于已有信息给出 Final Answer，"
            "不要再进行任何搜索。"
        )
    _SEARCH_CACHE["__count__"] = count + 1

    try:
        resp = requests.get(
            SEARCH_URL,
            params={"q": q, "format": "rss"},
            timeout=15,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        items = root.findall(".//item")[:5]
        if not items:
            result = f"搜索 '{q}' 没有返回任何结果，请换个关键词或稍后重试。"
        else:
            lines = []
            for i, item in enumerate(items, 1):
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                desc = re.sub(r"<[^>]+>", "", item.findtext("description") or "")
                desc = re.sub(r"\s+", " ", desc).strip()[:180]
                lines.append(f"{i}. {title}\n   摘要：{desc}\n   链接：{link}")
            result = "\n".join(lines)
        _SEARCH_CACHE[key] = result
        return result + "\n\n（搜索结果已返回。请立即基于以上内容回答用户，不要继续搜索。）"
    except requests.Timeout:
        return "搜索出错：请求超时（15 秒），请稍后重试。"
    except requests.RequestException as e:
        return f"搜索出错：网络请求失败（{str(e)[:120]}）。"
    except ET.ParseError:
        return "搜索出错：搜索服务返回的内容无法解析，请稍后重试。"
    except Exception as e:
        return f"搜索出错：{str(e)[:120]}"


tools = [calculator, get_current_date, get_current_time, get_weather,
         get_user_location, read_file, search_web]


# ---------------- 模型 + 记忆 + Agent ----------------

load_dotenv(BASE_DIR / ".env")
api_key = os.getenv("ZHIPU_API_KEY")
if not api_key or api_key.startswith("在这里填"):
    raise SystemExit(
        "缺少智谱 API Key：请在 D:\\Desktop\\AI\\.env 里填写 ZHIPU_API_KEY=你的密钥\n"
        "免费申请：https://open.bigmodel.cn （注册后在 API Keys 页面创建，无需充值）"
    )

llm = ChatOpenAI(
    model="glm-4-flash-250414",
    base_url="https://open.bigmodel.cn/api/paas/v4/",
    api_key=api_key,
    temperature=0,
    timeout=120,
    max_retries=0,
)

memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)


agent = initialize_agent(
    tools,
    llm,
    agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,  # 对话式：会自动带 chat_history
    memory=memory,
    verbose=False,          # 对话模式默认关思考链，否则每轮刷满屏；/verbose 可临时打开
    handle_parsing_errors=False,  # 解析失败直接抛异常，由 ask() 捞回答案
    max_iterations=8,
    agent_kwargs={"prefix": CUSTOM_PREFIX},
)

MAX_ATTEMPTS = 5
BASE_DELAY = 5.0


def classify_error(exc):
    """把各种网络/API 异常归类成一句中文提示。"""
    if isinstance(exc, (APITimeoutError, httpx.TimeoutException)):
        return "响应超时（ReadTimeout）", ""
    code = ""
    resp = getattr(exc, "response", None)
    if resp is not None:
        try:
            code = resp.json().get("error", {}).get("code", "")
        except Exception:
            pass
    if code == "1305":
        return "模型级过载", code
    return "速率限制/API 错误", code


def ask(question):
    """带退避地问一句。返回答案字符串；连续失败返回 None（不退出程序）。"""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            answer = agent.invoke(question)["output"]
            if isinstance(answer, str):
                answer = answer.strip()
                while answer.startswith("`") or answer.endswith("`"):
                    answer = answer.lstrip("`").rstrip("`").strip()
                # 模型偶尔漏写 Final Answer，LangChain 把半截思考链当 output 返回。
                # 这种不是答案，命中就当格式错误重试。
                if _looks_like_react_trace(answer):
                    if attempt == MAX_ATTEMPTS:
                        print("  本轮放弃：模型持续输出思考链片段，请换个问法再试。")
                        return None
                    delay = BASE_DELAY * (2 ** (attempt - 1))
                    print(f"  [{attempt}/{MAX_ATTEMPTS}] 输出是思考链片段，{delay:.1f} 秒后重试...")
                    time.sleep(delay)
                    continue
            return answer
        except (OutputParserException, ValueError) as exc:
            msg = str(exc)
            if "output parsing error" not in msg.lower() and not isinstance(exc, OutputParserException):
                raise
            answer = _extract_answer_from_parse_error(msg)
            # 兜底：恢复出来的也可能是半截思考链，命中就当没捞到，走下面的退避重试
            if answer and _looks_like_react_trace(answer):
                answer = None
            if answer:
                memory.save_context({"input": question}, {"output": answer})
                return answer
            # 与浏览器版一致：解析失败也退避重试，不要一次失败就放弃
            if attempt == MAX_ATTEMPTS:
                print("  输出格式错误且无法提取答案，本轮放弃（对话继续）。")
                return None
            delay = BASE_DELAY * (2 ** (attempt - 1))
            print(f"  [{attempt}/{MAX_ATTEMPTS}] 输出格式错误，{delay:.1f} 秒后重试...")
            time.sleep(delay)
        except (RateLimitError, APITimeoutError, APIError, httpx.HTTPError) as exc:
            hint, code = classify_error(exc)
            if attempt == MAX_ATTEMPTS:
                print(
                    f"本轮放弃：连续 {MAX_ATTEMPTS} 次调用失败（{hint}，code={code or '未知'}）。\n"
                    "免费档 14:00-18:00 高峰期并发压得最低，建议错峰再试。对话不会退出。"
                )
                return None
            delay = BASE_DELAY * (2 ** (attempt - 1))
            delay += random.uniform(0, delay * 0.3)
            print(f"  [{attempt}/{MAX_ATTEMPTS}] {hint}（code={code or '未知'}），{delay:.1f} 秒后重试...")
            time.sleep(delay)
    return None


def show_history():
    msgs = memory.load_memory_variables({})["chat_history"]
    if not msgs:
        print("（还没有对话记录）")
        return
    for i, msg in enumerate(msgs, 1):
        role = "你" if type(msg).__name__ == "HumanMessage" else "AI"
        text = msg.content if isinstance(msg.content, str) else str(msg.content)
        print(f"  {i:02d} {role}: {text[:100]}")


HELP = (
    "内置命令：\n"
    "  /help       显示帮助\n"
    "  /verbose    切换思考链显示（默认关，调试时打开）\n"
    "  /history    查看当前对话记忆\n"
    "  /clear      清空记忆，重新开始一段对话\n"
    "  /image 路径  分析本地图片，如 /image D:/照片.jpg\n"
    "  /quit       退出（也可输入 exit / bye，或按 Ctrl+C）"
)


def main():
    print("=" * 56)
    print("交互式 Agent 已就绪（智谱 glm-4-flash-250414，免费档）")
    print("解析器版本: v2-20261203（解析失败直接捞答案，不会刷屏死循环）")
    print("直接输入问题开始对话；输入 /help 查看命令，/quit 退出。")
    print("提示：高峰期可能限流，程序会自动退避重试，不会因一轮失败而退出。")
    print("=" * 56)

    while True:
        try:
            user_input = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in ("/quit", "/exit", "quit", "exit", "bye", "/bye"):
            print("已退出。")
            break
        elif cmd in ("/help", "help", "?"):
            print(HELP)
        elif cmd == "/verbose":
            agent.verbose = not agent.verbose
            print(f"思考链显示：{'开' if agent.verbose else '关'}")
        elif cmd == "/history":
            show_history()
        elif cmd == "/clear":
            memory.clear()
            _READ_CACHE.clear()
            _SEARCH_CACHE.clear()
            _LOCATION_STATE.clear()
            print("记忆已清空，重新开始。")
        elif user_input.startswith("/image "):
            img_path = user_input[7:].strip().strip('"').strip("'")
            if not img_path:
                print("用法：/image 图片路径，例如 /image D:/照片.jpg")
                continue
            try:
                with open(img_path, "rb") as f:
                    image_bytes = f.read()
                print("正在识别图片...")
                answer, err = vision_util.analyze_image(image_bytes, filename=img_path)
                if err:
                    print(f"\nAI：图片分析失败：{err}")
                else:
                    print(f"\nAI：{answer}")
            except FileNotFoundError:
                print(f"找不到图片：{img_path}")
            except Exception as e:
                print(f"读取图片失败：{type(e).__name__} {str(e)[:120]}")
        else:
            answer = ask(user_input)
            if answer is not None:
                print(f"\nAI：{answer}")


if __name__ == "__main__":
    main()
