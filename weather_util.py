"""天气查询工具函数：主源 wttr.in（快），备用 Open-Meteo（稳）。

两个 Agent 版本（agent_core.py / agent_chat.py）共用本模块，避免重复代码。
两个源都免费、无需 API Key。
"""
import re
import requests

WTTR_URL = "https://wttr.in/{city}?format=j1"
GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
DEFAULT_CITY = "正定"
_GEO_CACHE = {}
_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

# wttr.in 英文天气描述 → 中文
WTTR_DESC = {
    "Sunny": "晴", "Clear": "晴", "Mainly sunny": "晴间多云",
    "Partly sunny": "多云", "Mostly sunny": "晴间多云",
    "Cloudy": "阴", "Overcast": "阴", "Mainly cloudy": "多云",
    "Partly cloudy": "多云", "Mist": "薄雾", "Fog": "雾",
    "Freezing fog": "冻雾", "Light rain": "小雨", "Rain": "中雨",
    "Heavy rain": "大雨", "Moderate rain": "中雨", "Light drizzle": "小毛毛雨",
    "Drizzle": "毛毛雨", "Freezing drizzle": "冻毛毛雨",
    "Light snow": "小雪", "Snow": "中雪", "Heavy snow": "大雪",
    "Sleet": "雨夹雪", "Hail": "冰雹", "Thunderstorm": "雷阵雨",
    "Blizzard": "暴风雪", "Smoky haze": "烟霾", "Haze": "霾",
    "Dust": "扬尘", "Sand": "沙尘",
}


def _desc_cn(text):
    """把 wttr.in 的英文天气描述翻成中文。"""
    text = (text or "").strip()
    if text in WTTR_DESC:
        return WTTR_DESC[text]
    # 复合描述：逐词替换，如 "Light rain shower" → "小雨 shower"
    result = text
    for en, cn in sorted(WTTR_DESC.items(), key=lambda x: -len(x[0])):
        result = result.replace(en, cn)
    return result


def _query_wttr(place):
    """主源：wttr.in，返回 (结果字符串, 是否成功)。"""
    try:
        resp = requests.get(WTTR_URL.format(city=requests.utils.quote(place)),
                            timeout=20, headers=_HEADERS)
        resp.raise_for_status()
        data = resp.json()
        cur = data["current_condition"][0]
        days = data.get("weather") or []
        today = days[0] if days else {}
        desc = _desc_cn((cur.get("weatherDesc") or [{}])[0].get("value", ""))
        parts = [f"{place}当前天气：{desc}"]
        if cur.get("temp_C"):
            parts.append(f"气温 {cur['temp_C']}°C")
        if today.get("maxtempC") and today.get("mintempC"):
            parts.append(f"今日 {today['mintempC']}°C ~ {today['maxtempC']}°C")
        if cur.get("humidity"):
            parts.append(f"湿度 {cur['humidity']}%")
        if cur.get("windspeedKmph"):
            parts.append(f"风速 {cur['windspeedKmph']} km/h")
        if len(days) > 1:
            tmr = days[1]
            noon = (tmr.get("hourly") or [{}])[4]
            tdesc = _desc_cn((noon.get("weatherDesc") or [{}])[0].get("value", ""))
            rain = noon.get("chanceofrain", "0")
            rng = ""
            if tmr.get("maxtempC") and tmr.get("mintempC"):
                rng = f"，{tmr['mintempC']}°C ~ {tmr['maxtempC']}°C"
            parts.append(f"明天 {tdesc}{rng}，降雨概率 {rain}%")
        return "，".join(parts) + "。", True
    except Exception:
        return "", False


def _query_open_meteo(place):
    """备用源：Open-Meteo（需要地理编码，国内偶尔慢）。"""
    try:
        loc = _GEO_CACHE.get(place)
        if loc is None:
            geo = requests.get(GEO_URL,
                               params={"name": place, "count": 1, "language": "zh"},
                               timeout=20, headers=_HEADERS)
            geo.raise_for_status()
            results = geo.json().get("results") or []
            if not results:
                return "", False
            loc = results[0]
            _GEO_CACHE[place] = loc
        resp = requests.get(WEATHER_URL, params={
            "latitude": loc["latitude"], "longitude": loc["longitude"],
            "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min",
            "timezone": "Asia/Shanghai", "forecast_days": 2,
        }, timeout=20, headers=_HEADERS)
        resp.raise_for_status()
        data = resp.json()
        cur = data.get("current", {})
        daily = data.get("daily", {})
        codes = daily.get("weather_code") or []
        tmaxs = daily.get("temperature_2m_max") or []
        tmins = daily.get("temperature_2m_min") or []
        # Open-Meteo WMO 代码 → 中文
        wmo = {0: "晴", 1: "晴间多云", 2: "多云", 3: "阴", 45: "雾", 48: "冻雾",
               51: "小毛毛雨", 53: "毛毛雨", 55: "大毛毛雨", 61: "小雨", 63: "中雨",
               65: "大雨", 71: "小雪", 73: "中雪", 75: "大雪", 80: "阵雨",
               81: "中阵雨", 82: "强阵雨", 95: "雷阵雨", 96: "雷暴冰雹", 99: "强雷暴冰雹"}
        desc = wmo.get(cur.get("weather_code"), "未知")
        parts = [f"{place}当前天气：{desc}"]
        if cur.get("temperature_2m") is not None:
            parts.append(f"气温 {cur['temperature_2m']}°C")
        if tmaxs and tmins:
            parts.append(f"今日 {tmins[0]}°C ~ {tmaxs[0]}°C")
        if cur.get("relative_humidity_2m") is not None:
            parts.append(f"湿度 {cur['relative_humidity_2m']}%")
        if cur.get("wind_speed_10m") is not None:
            parts.append(f"风速 {cur['wind_speed_10m']} km/h")
        if len(codes) > 1:
            rng = f"，{tmins[1]}°C ~ {tmaxs[1]}°C" if len(tmins) > 1 and len(tmaxs) > 1 else ""
            parts.append(f"明天 {wmo.get(codes[1], '未知')}{rng}")
        return "，".join(parts) + "。", True
    except Exception:
        return "", False


def get_weather_text(city):
    """查询天气，返回格式化字符串。主源 wttr.in → 备用 Open-Meteo → 错误提示。"""
    place = (city or "").strip()
    if "```" in place:
        place = re.sub(r"```[a-zA-Z]*", "", place).strip()
    place = place.splitlines()[0].strip() if place else ""
    if len(place) >= 2 and place[0] in ("'", '"') and place[-1] == place[0]:
        place = place[1:-1].strip()
    place = re.sub(r"(的)?天气.*$", "", place).strip() or DEFAULT_CITY

    result, ok = _query_wttr(place)
    if ok:
        return result
    result, ok = _query_open_meteo(place)
    if ok:
        return result
    return f"天气查询失败：两个数据源都不可用（{place}），请稍后重试。"
