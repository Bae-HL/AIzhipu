"""位置工具函数：IP 定位 + 按城市返回相关信息（时间/天气提示）。

免费、无需 API Key，两个 Agent 版本（agent_core.py / agent_chat.py）共用。

重要限制：
- 本地运行时，IP 定位到的是用户自己，准确。
- 云端（如 Streamlit Cloud）运行时，IP 定位到的是服务器所在地（通常是美国），
  不是用户真实位置。此时应让用户手动指定城市，工具会优先用手动值。
"""
import requests

IPAPI_URL = "http://ip-api.com/json/"
_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
# 中国时区固定 UTC+8；扩展时可按 region 映射，这里先覆盖最常见的场景
CN_UTC_OFFSET = 8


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


def location_advice(city, region="", country=""):
    """根据位置给出下一步可查的信息提示（时间、天气等）。"""
    lines = [describe_location(city, region, country)]
    if "中国" in (country or "") or not country:
        lines.append("该地区使用北京时间（UTC+8）。")
    lines.append(f"可以据此回答：当地时间、{city or '该地区'}的天气等。")
    return "\n".join(lines)
