"""图片分析：调用智谱免费视觉模型 glm-4v-flash，OpenAI 兼容接口。

- 图片以 base64 data URL 传给模型，无需图床、无需额外密钥。
- 模型名锁定 glm-4v-flash（免费档）。新版 glm-4.6v-flash 实测高峰期 1305 限流，暂不用。
- 该模型输出上限 1024 tokens，max_tokens 不要超过 1024，否则 400 报错。
"""
import base64

from openai import OpenAI

import agent_core

VISION_MODEL = "glm-4v-flash"
MAX_BYTES = 15 * 1024 * 1024          # 15MB，超过容易被网关拒绝
DEFAULT_QUESTION = "请详细描述这张图片的内容。如果图中有文字，请尽量把它们识别出来。"


def analyze_image(image_bytes, question=DEFAULT_QUESTION, filename="image.png"):
    """分析图片并返回文字答案。image_bytes 是图片的原始 bytes。

    返回 (answer, error)：成功时 error 为 None，失败时 answer 为 None。
    """
    if not image_bytes:
        return None, "图片内容为空。"
    if len(image_bytes) > MAX_BYTES:
        return None, f"图片超过 15MB 上限（当前 {len(image_bytes) / 1024 / 1024:.1f}MB），请压缩后再传。"

    # 按文件扩展名推断 MIME（不依赖 imghdr，Py3.13 已移除该模块）
    ext_map = {"jpeg": "jpeg", "jpg": "jpeg", "png": "png", "gif": "gif",
               "bmp": "bmp", "webp": "webp"}
    ext = (filename.rsplit(".", 1)[-1] if "." in filename else "png").lower()
    ext = ext_map.get(ext, "png")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
    b64 = base64.b64encode(image_bytes).decode("ascii")
    data_url = f"data:{mime};base64,{b64}"

    api_key = agent_core._get_api_key()
    if not api_key:
        return None, "缺少智谱 API Key，请检查 .env 或云端 Secrets。"

    client = OpenAI(api_key=api_key, base_url=agent_core.BASE_URL,
                    timeout=120, max_retries=0)
    try:
        resp = client.chat.completions.create(
            model=VISION_MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": (question or DEFAULT_QUESTION).strip()},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }],
            max_tokens=1024,
            temperature=0,
        )
        answer = (resp.choices[0].message.content or "").strip()
        if not answer:
            return None, "模型没有返回内容，请换个问题再试。"
        return answer, None
    except Exception as e:
        return None, f"图片分析失败：{type(e).__name__} {str(e)[:160]}"
