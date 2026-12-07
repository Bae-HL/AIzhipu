# 我的 AI Agent 项目

代码版 ReAct Agent：智谱免费模型 + 7 个工具 + 多轮记忆 + 图片分析 + 命令行/浏览器双界面。

详细搭建手册：[D:\Desktop\training\实验\25-Windows搭建LangChain-ReAct-Agent详细步骤.md](D:\Desktop\training\实验\25-Windows搭建LangChain-ReAct-Agent详细步骤.md)

---

## 快速开始（选一个入口）

| 入口 | 怎么启动 | 适合 |
|------|----------|------|
| **命令行版** | 双击 `启动命令行版Agent.bat` | 学习、调试、看输出 |
| **浏览器版** | 双击 `启动浏览器版Agent.bat`，浏览器打开 http://localhost:8501 | 像聊天一样用 |

两个入口功能完全一样，共用同一套内核和工具。只是界面不同。

> 首次使用：确认 `.env` 里已填 `ZHIPU_API_KEY`（免费申请：https://open.bigmodel.cn）。
> 关闭启动窗口即停止服务。

---

## 它能干什么

| 你问 | 它怎么回应 |
|------|-----------|
| 365//7 等于多少？ | 调 `calculator` 算 |
| 今天几号？ / 今天星期几？ | 调 `get_current_date`（可指定城市，留空为北京时间） |
| 现在几点了？ / 纽约现在几点？ | 调 `get_current_time`（**带城市返回该地当地时间**，留空为北京时间） |
| 我在正定，天气怎么样？ | 调 `get_user_location`：位置 + 当地时间 + 天气一次返回 |
| 正定天气怎么样？ / 明天会下雨吗？ | 调 `get_weather`（默认正定，可指定城市） |
| 读一下 demo.txt | 调 `read_file`（只能读 `allowed` 目录里的 .txt/.md） |
| 今天有什么新闻？ | 调 `search_web`（Bing 搜索，免费） |
| 上传一张图片问"图里是什么" | 走视觉模型 `glm-4v-flash`（网页上传区 / 命令行 `/image`） |
| 胃酸是什么？ | **不调工具**，直接用模型知识回答 |
| 我刚才问的什么？ | 不调工具，从会话记忆里找 |

**关键点**：工具是按需调用的——静态常识不查，实时/不确定的才查。

---

## 文件结构

```
D:\Desktop\AI\
├─ .env                       # 密钥（不要提交/分享）
├─ agent_env\                 # 虚拟环境（Python 3.11，锁 langchain<1.0）
├─ 启动命令行版Agent.bat       # 入口①
├─ 启动浏览器版Agent.bat       # 入口②
├─ agent_chat.py              # 命令行版（输入循环 + 内置命令）
├─ agent_web.py               # 浏览器版（Streamlit 界面）
├─ agent_core.py              # 共用内核：模型 + 记忆 + 工具 + 退避
├─ weather_util.py            # 天气查询模块（wttr.in 主 / Open-Meteo 备）
├─ location_util.py           # IP 定位 + 城市时区映射（zoneinfo）+ 脏参数清洗
├─ vision_util.py             # 图片分析（智谱 glm-4v-flash，base64 传图）
├─ parse_helper.py            # 解析恢复 + 思考链检测（两版共用，改这一处生效）
├─ requirements.txt           # 云端依赖清单（含 tzdata / Pillow）
├─ allowed\                   # read_file 白名单目录
│   └─ demo.txt
├─ test_env.py                # 环境自检（能否连上智谱）
├─ eval_agent.py              # 回归评测（37 条离线 + 3 条可选端到端）
├─ agent_demo*.py             # 早期单工具/多工具教学脚本
├─ agent_memory.py            # 记忆教学脚本
└─ agent_file.py              # 文件工具教学脚本
```

**改代码时的原则**：工具逻辑只改 `agent_core.py`（浏览器版用）和 `agent_chat.py`（命令行版用）各一份；天气逻辑只改 `weather_util.py`；位置/时区逻辑只改 `location_util.py`；图片分析只改 `vision_util.py`；解析恢复/思考链检测只改 `parse_helper.py`（这几个公共模块两个版本都 import，改一处即可）。**改完必须重启服务**，Python 不热加载。

**密钥安全**：`.gitignore` 已忽略 `.env`、`.streamlit/`（整个目录，含模板），真实密钥只在本地 `.env` 和云端平台 Secrets 里。上传用精确 `git add` 文件名，别用 `git add .`。

---

## 改完代码怎么验证（回归评测）

改完 `agent_core.py` / `agent_chat.py` / `location_util.py` 后，跑：

```bash
cd D:/Desktop/AI
"D:/Desktop/AI/agent_env/Scripts/python.exe" eval_agent.py
```

**37 条离线评测**，不读密钥、不联网、秒级完成，覆盖：脏参数清洗、城市时区解析（纽约/东京/伦敦/巴黎/正定/英文别名/未收录回退）、时间工具正确性、工具 schema、计算器、图片分析模块校验、思考链污染检测（含带反引号的漏网场景、恢复路径、短答案不被误杀）。全绿才说明没弄坏。

想连模型验证端到端（可能撞上限流，耗时 1–3 分钟）：

```bash
"D:/Desktop/AI/agent_env/Scripts/python.exe" eval_agent.py --e2e
```

当前实测（2026-12-07）：离线 **37/37** 全过，加 `--e2e` 后 **40/40** 全过。非零退出码 = 有失败项，脚本会列出具体哪条。

---

## 命令行版内置命令

| 命令 | 作用 |
|------|------|
| `/help` | 显示帮助 |
| `/verbose` | 切换思考链显示（默认关，调试时开） |
| `/history` | 查看当前对话记忆 |
| `/clear` | 清空记忆重新开始（会同时清文件/搜索缓存） |
| `/image D:/照片.jpg` | 分析本地图片（默认问题：描述内容并识别文字） |
| `/quit` | 退出（exit / bye 也行，Ctrl+C 也行） |

---

## 常见问题

**Q：提示缺少 API Key？**
A：在 `.env` 里写 `ZHIPU_API_KEY=你的密钥`，去 https://open.bigmodel.cn 注册后在 API Keys 页面创建，免费不用充值。

**Q：回答很慢 / 报 429 或 1305？**
A：智谱免费档 14:00–18:00 高峰期限流，程序会自动退避重试，不会崩。错峰再试，或换模型（见手册 §8）。

**Q：答案末尾多了个 `````？**
A：已修复——正常路径和解析恢复路径都会剥掉首尾反引号。

**Q：偶尔答出 `Thought: get_current_time` 这种东西？**
A：已修复——模型偶尔漏写 `Final Answer:`，把半截思考链吐出来。根因是**带反引号的 `Thought:` 绕过清洗**（如 `` `Thought: get_current_time ``，剥反引号后才现形）。现在 `parse_helper.recover_answer()` 先剥反引号再检测思考链，`ask()` 的正常返回和异常恢复两条路径也都兜底检测，命中就自动退避重试，不会把思考链当答案给你。已连续 15 次端到端验证 0 污染。

**Q：问"你好"就刷屏 `Could not parse LLM output`，最后 `iteration limit`？**
A：你开的是**改代码之前的旧窗口**。Python 启动时把代码读进内存，改文件不影响已运行的进程。**关掉窗口，重新双击 bat 启动**，看到横幅 `解析器版本: v2-20261203` 就是新版——新版"你好"直接回，不会刷屏。

**Q：问"纽约几点"答成北京时间？**
A：已修复——时间工具支持可选城市参数，带城市返回该地当地时间（用 `zoneinfo` 按时区算，离线准确），留空才是北京时间。问国外城市记得把城市名带上。

**Q：云端版问"我在哪"定位到美国？**
A：正常——云端 Python 跑在美国服务器，IP 定位拿到的是服务器出口 IP。云端请直接说城市名（"我在正定"），工具以你说的为准；本地版 IP 定位才准。

**Q：问天气很慢？**
A：已用 wttr.in 做主源（通常 1–3 秒），Open-Meteo 备用。

**Q：想换模型 / 换服务商？**
A：同家换模型只改 `agent_core.py` 里的 `MODEL`；换服务商要同时改 `MODEL`、`BASE_URL` 和 `.env` 里的 Key。详见手册 §8。

---

## 技术栈

- Python 3.11（venv：`agent_env`）
- `langchain<1.0` + `langchain-openai<1.0`（旧版 `initialize_agent` API）
- 智谱 GLM-4 Flash（`glm-4-flash-250414`，OpenAI 兼容接口）
- Streamlit（浏览器界面）
- `requests` + `xml.etree`（Bing RSS 搜索，无额外依赖）
- wttr.in / Open-Meteo（天气，免费无 key）
- `zoneinfo` + `tzdata`（城市时区，离线计算当地时间）
- `glm-4v-flash`（智谱免费视觉模型，图片分析）

---

*代码是教学 demo，不是生产系统——没有持久化、权限、评测、灰度。生产化差距见手册 §9。*
