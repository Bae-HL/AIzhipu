"""浏览器版 Agent：Streamlit 聊天界面。

启动：
    cd /d D:\\Desktop\\AI
    agent_env\\Scripts\\activate
    streamlit run agent_web.py

浏览器会自动打开 http://localhost:8501
功能：多轮对话、思考链展开、清空对话、自动退避重试（复用 agent_core）。
"""
import streamlit as st

from agent_core import AgentSession
import vision_util

st.set_page_config(page_title="我的 Agent", page_icon="🤖", layout="wide")

st.title("我的 AI Agent")
st.caption("代码版 Agent 的浏览器界面 · 智谱免费模型 · 支持多轮记忆与工具调用")


# ---- 关键：AgentSession 放进 session_state，避免每次交互都重建（否则记忆会丢）----
if "session" not in st.session_state:
    try:
        st.session_state.session = AgentSession()
    except RuntimeError as e:
        st.error(str(e))
        st.stop()
if "messages" not in st.session_state:
    st.session_state.messages = []   # 界面显示用的消息列表


# ---- 侧边栏：控制区 ----
with st.sidebar:
    st.header("控制")
    show_trace = st.checkbox("显示思考链", value=False, help="展开每轮 Answer 前的 Thought / Action / Observation")
    if st.button("清空对话记忆", use_container_width=True):
        st.session_state.session.clear()
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.subheader("可用工具")
    st.markdown(
        "- calculator：算数学表达式\n"
        "- get_current_date：取今天日期（可指定城市，留空为北京时间）\n"
        "- get_current_time：查几点（可指定城市，如「纽约几点」；留空为北京时间）\n"
        "- get_weather：查天气含明天预报（默认正定，也可指定城市）\n"
        "- get_user_location：获取我的位置，并给出当地时间和天气\n"
        "- read_file：读白名单目录里的 .txt / .md\n"
        "- search_web：联网搜索（Bing，免费）— 问新闻、天气、最新事件时会自动调用"
    )
    st.divider()
    st.caption("提示：免费档 14:00-18:00 容易限流，程序会自动退避重试，失败也不会崩。")
    st.caption("位置提示：本地运行时按 IP 定位到你自己；云端服务器运行时 IP 不准，请直接说城市名。")
    st.divider()
    st.subheader("📷 图片分析")
    st.caption("上传图片，让 AI 识别内容 / 读文字 / 回答问题（智谱免费视觉模型）")


# ---- 渲染历史消息 ----
for role, content in st.session_state.messages:
    with st.chat_message(role):
        st.markdown(content)


# ---- 图片上传与分析（独立于聊天，走视觉模型） ----
with st.expander("📷 上传图片并分析（点击展开）", expanded=False):
    uploaded = st.file_uploader(
        "选择图片（png / jpg / jpeg / webp / gif / bmp，最大 15MB）",
        type=["png", "jpg", "jpeg", "webp", "gif", "bmp"],
    )
    img_question = st.text_input(
        "想问图片什么问题？",
        value=vision_util.DEFAULT_QUESTION,
        help="留空则用默认：详细描述图片内容并识别文字",
    )
    if uploaded is not None:
        st.image(uploaded, caption=f"已上传：{uploaded.name}", use_container_width=True)
    if st.button("分析这张图片", type="primary", use_container_width=True):
        if uploaded is None:
            st.warning("请先选择一张图片。")
        else:
            with st.spinner("正在识别图片..."):
                answer, err = vision_util.analyze_image(
                    uploaded.getvalue(), img_question, uploaded.name
                )
            if err:
                st.error(err)
                st.session_state.messages.append(("assistant", f"图片分析失败：{err}"))
            else:
                st.markdown("**识别结果：**")
                st.markdown(answer)
                st.session_state.messages.append(("user", f"[图片] {uploaded.name}：{img_question}"))
                st.session_state.messages.append(("assistant", answer))


# ---- 输入框与回复 ----
if prompt := st.chat_input("输入你的问题，例如：365//7 等于多少？"):
    # 用户消息
    st.session_state.messages.append(("user", prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    # Agent 回复
    with st.chat_message("assistant"):
        status = st.empty()
        trace_box = st.expander("思考链", expanded=False) if show_trace else None

        def on_status(msg):
            status.caption(msg)

        trace = [] if show_trace else None
        with st.spinner("思考中..."):
            answer = st.session_state.session.ask(prompt, trace=trace, on_status=on_status)
        status.empty()

        if answer is not None:
            st.markdown(answer)
            st.session_state.messages.append(("assistant", answer))
        else:
            tip = "调用失败，本轮未返回答案。请稍后再试（可错峰或换模型），对话仍可继续。"
            st.warning(tip)
            st.session_state.messages.append(("assistant", tip))

        if trace_box is not None:
            with trace_box:
                for line in trace:
                    st.code(line, language="text")
