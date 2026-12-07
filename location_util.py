"""位置/时区工具函数：IP 定位 + 按城市返回当地时间。

免费、无需 API Key，两个 Agent 版本（agent_core.py / agent_chat.py）共用。

重要限制：
- 本地运行时，IP 定位到的是用户自己，准确。
- 云端（如 Streamlit Cloud）运行时，IP 定位到的是服务器所在地（通常是美国），
  不是用户真实位置。此时应让用户手动指定城市，工具会优先用手动值。
- 时间计算用 Python 标准库 zoneinfo（IANA 时区库），完全离线，不受机器时区影响。
  Windows 需安装 tzdata 包（见 requirements.txt）。
"""
from datetime import datetime
import re

import requests
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

IPAPI_URL = "http://ip-api.com/json/"
_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

WEEKDAYS_CN = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]

# 城市/国家名（中英文）→ IANA 时区。覆盖常见国际城市 + 中国主要城市。
# 未命中的城市回退到 UTC+8（北京时间），并在结果里标注"按北京时间估算"。
CITY_TZ = {
    # 中国（全部 UTC+8）
    "北京": "Asia/Shanghai", "上海": "Asia/Shanghai", "广州": "Asia/Shanghai",
    "深圳": "Asia/Shanghai", "天津": "Asia/Shanghai", "重庆": "Asia/Shanghai",
    "成都": "Asia/Shanghai", "武汉": "Asia/Shanghai", "西安": "Asia/Shanghai",
    "南京": "Asia/Shanghai", "杭州": "Asia/Shanghai", "石家庄": "Asia/Shanghai",
    "正定": "Asia/Shanghai", "郑州": "Asia/Shanghai", "济南": "Asia/Shanghai",
    "青岛": "Asia/Shanghai", "沈阳": "Asia/Shanghai", "哈尔滨": "Asia/Shanghai",
    "长春": "Asia/Shanghai", "大连": "Asia/Shanghai", "太原": "Asia/Shanghai",
    "长沙": "Asia/Shanghai", "合肥": "Asia/Shanghai", "昆明": "Asia/Shanghai",
    "贵阳": "Asia/Shanghai", "南宁": "Asia/Shanghai", "福州": "Asia/Shanghai",
    "厦门": "Asia/Shanghai", "南昌": "Asia/Shanghai", "兰州": "Asia/Shanghai",
    "乌鲁木齐": "Asia/Shanghai", "拉萨": "Asia/Shanghai", "海口": "Asia/Shanghai",
    "三亚": "Asia/Shanghai", "香港": "Asia/Hong_Kong", "中国香港": "Asia/Hong_Kong",
    "澳门": "Asia/Macau", "中国澳门": "Asia/Macau",
    "台北": "Asia/Taipei", "中国台湾": "Asia/Taipei", "台湾": "Asia/Taipei",
    "beijing": "Asia/Shanghai", "shanghai": "Asia/Shanghai",
    "guangzhou": "Asia/Shanghai", "shenzhen": "Asia/Shanghai",
    "zhengding": "Asia/Shanghai", "china": "Asia/Shanghai",
    # 国际城市
    "纽约": "America/New_York", "美国纽约": "America/New_York", "new york": "America/New_York",
    "洛杉矶": "America/Los_Angeles", "美国洛杉矶": "America/Los_Angeles", "los angeles": "America/Los_Angeles",
    "旧金山": "America/Los_Angeles", "三藩市": "America/Los_Angeles", "san francisco": "America/Los_Angeles",
    "芝加哥": "America/Chicago", "chicago": "America/Chicago",
    "华盛顿": "America/New_York", "washington": "America/New_York",
    "波士顿": "America/New_York", "boston": "America/New_York",
    "西雅图": "America/Los_Angeles", "seattle": "America/Los_Angeles",
    "美国": "America/New_York", "usa": "America/New_York", "united states": "America/New_York",
    "伦敦": "Europe/London", "英国伦敦": "Europe/London", "london": "Europe/London",
    "英国": "Europe/London", "uk": "Europe/London",
    "巴黎": "Europe/Paris", "paris": "Europe/Paris", "法国": "Europe/Paris",
    "柏林": "Europe/Berlin", "berlin": "Europe/Berlin", "德国": "Europe/Berlin",
    "罗马": "Europe/Rome", "rome": "Europe/Rome", "意大利": "Europe/Rome",
    "莫斯科": "Europe/Moscow", "moscow": "Europe/Moscow", "俄罗斯": "Europe/Moscow",
    "东京": "Asia/Tokyo", "日本东京": "Asia/Tokyo", "tokyo": "Asia/Tokyo", "日本": "Asia/Tokyo",
    "大阪": "Asia/Tokyo", "osaka": "Asia/Tokyo",
    "首尔": "Asia/Seoul", "汉城": "Asia/Seoul", "seoul": "Asia/Seoul", "韩国": "Asia/Seoul",
    "新加坡": "Asia/Singapore", "singapore": "Asia/Singapore",
    "曼谷": "Asia/Bangkok", "bangkok": "Asia/Bangkok", "泰国": "Asia/Bangkok",
    "吉隆坡": "Asia/Kuala_Lumpur", "kuala lumpur": "Asia/Kuala_Lumpur",
    "雅加达": "Asia/Jakarta", "jakarta": "Asia/Jakarta",
    "孟买": "Asia/Kolkata", "mumbai": "Asia/Kolkata", "印度": "Asia/Kolkata",
    "新德里": "Asia/Kolkata", "delhi": "Asia/Kolkata",
    "迪拜": "Asia/Dubai", "dubai": "Asia/Dubai",
    "悉尼": "Australia/Sydney", "sydney": "Australia/Sydney", "澳大利亚": "Australia/Sydney",
    "墨尔本": "Australia/Melbourne", "melbourne": "Australia/Melbourne",
    "奥克兰": "Pacific/Auckland", "auckland": "Pacific/Auckland",
    "多伦多": "America/Toronto", "toronto": "America/Toronto", "加拿大": "America/Toronto",
    "温哥华": "America/Vancouver", "vancouver": "America/Vancouver",
    "圣保罗": "America/Sao_Paulo", "sao paulo": "America/Sao_Paulo", "巴西": "America/Sao_Paulo",
    "开罗": "Africa/Cairo", "cairo": "Africa/Cairo", "埃及": "Africa/Cairo",
    "约翰内斯堡": "Africa/Johannesburg", "johannesburg": "Africa/Johannesburg",
}


def locate_by_ip():
    """根据出口 IP 定位，返回 dict(city, region, country, ok)。失败返回 ok=False。"""
    try:
        resp = requests.get(
            IPAPI_URL,
            params={"lang": "zh-CN", "fields": "status,country,regionName,city,query"},
            timeout=10,
            headers=_HEADERS,
        )
        data = resp.json()
        if data.get("status") != "success":
            return {"city": "", "region": "", "country": "", "ok": False}
        return {
            "city": data.get("city") or "",
            "region": data.get("regionName") or "",
            "country": data.get("country") or "",
            "ok": True,
        }
    except Exception:
        return {"city": "", "region": "", "country": "", "ok": False}


def describe_location(city="", region="", country="", source="手动指定"):
    """把位置信息格式化成给 Agent/用户看的中文描述。"""
    parts = [p for p in (country, region, city) if p]
    where = " ".join(parts) if parts else "未知位置"
    return f"用户当前位置：{where}（来源：{source}）"


def clean_city(city):
    """清洗 LLM 可能传来的脏城市名：代码块、引号、换行、前缀说明。"""
    raw = (city or "").strip()
    if "```" in raw:
        raw = re.sub(r"```[a-zA-Z]*", "", raw).strip()
    place = raw.splitlines()[0].strip() if raw else ""
    if len(place) >= 2 and place[0] in ("'", '"') and place[-1] == place[0]:
        place = place[1:-1].strip()
    place = re.sub(r"^(我的位置是|用户在|位置：|城市：)", "", place).strip()
    return place


def resolve_timezone(city, country=""):
    """把城市名解析成 IANA 时区字符串。未命中返回 None。"""
    candidates = [city, country]
    for name in candidates:
        if not name:
            continue
        key = name.strip().lower()
        if key in CITY_TZ:
            return CITY_TZ[key]
        # 去掉常见后缀再匹配，如"纽约市"→"纽约"
        for suffix in ("市", "市辖区", "特别行政区", "省"):
            if key.endswith(suffix):
                trimmed = key[:-len(suffix)]
                if trimmed in CITY_TZ:
                    return CITY_TZ[trimmed]
    return None


def local_time_text(city, country=""):
    """返回该城市的当地时间字符串，并标注时区来源。

    返回 (text, tz_name, exact)：
    - text: 形如 "2026-12-04 03:05:12 星期五"
    - tz_name: IANA 时区名，如 America/New_York
    - exact: True=精确按城市时区，False=未命中按北京时间估算
    """
    tz_name = resolve_timezone(city, country)
    if tz_name:
        try:
            now = datetime.now(ZoneInfo(tz_name))
            wd = WEEKDAYS_CN[now.weekday()]
            return now.strftime("%Y-%m-%d %H:%M:%S") + " " + wd, tz_name, True
        except ZoneInfoNotFoundError:
            pass
    # 未命中：回退北京时间（UTC+8），明确标注
    from datetime import timedelta, timezone
    now = datetime.now(timezone.utc) + timedelta(hours=8)
    wd = WEEKDAYS_CN[now.weekday()]
    return now.strftime("%Y-%m-%d %H:%M:%S") + " " + wd, "UTC+8（估算）", False
