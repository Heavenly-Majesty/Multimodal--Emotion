# 多模态情感分析数字人 (Multimodal Emotion Digital Human)

一个支持**人脸图像、文本、语音**三模态融合的实时情感分析与共情交互数字人系统。项目内置基于在线自适应加权（BIM-TTA）的多模态融合模块，能够在部分模态缺失的情况下稳定运行，并通过 Web 界面（2D 数字人）与大模型实现简短的共情回复交互。

> 提供 **Web 交互版** 和 **本地命令行实时版** 两种运行方式。

## 目录结构

```
multimodal-emotion-digital-human/
├── app.py                   # Flask + Socket.IO 服务端入口
├── multimodal_emotion.py    # 多模态情感分析与自适应融合核心类
├── realtime_analyzer.py     # 本地命令行实时分析版
├── templates/
│   └── digital_human2.html  # Web 2D 数字人前端页面（注意与 app.py 模板名保持一致）
├── .env.example             # 环境变量示例文件
├── .gitignore               # Git 忽略规则
├── requirements.txt         # Python 依赖清单
└── README.md                # 项目说明文档
```

> 运行时程序会在根目录临时使用 `./picture/`、`./audio/` 存放音视频缓存，并在 `./model/` 下读取本地模型权重。

## 快速启动

### 1. 克隆仓库并安装依赖

```bash
git clone <你的仓库地址>
cd <你的仓库目录>

# 建议创建虚拟环境
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 准备本地模型权重

本项目默认从 `./model/` 目录加载以下两个本地模型：

| 用途 | 默认路径 | 说明 |
| --- | --- | --- |
| 文本情绪分类模型 | `./model/local_emotion_model` | 请替换为你的模型来源（如 Hugging Face 模型名或下载地址） |
| 语音转录模型 | `./model/whisper-small` | 可从 Hugging Face 下载 `openai/whisper-small` 并放入该目录 |

### 3. 创建临时目录与配置环境变量

```bash
mkdir -p picture audio
cp .env.example .env
```

编辑 `.env` 文件或直接在终端中设置环境变量：

```bash
# Linux / macOS
export LLM_API_KEY="your_deepseek_api_key"
export LLM_BASE_URL="https://api.deepseek.com"
export LLM_MODEL="deepseek-chat"

# Windows (PowerShell)
$env:LLM_API_KEY="your_deepseek_api_key"
$env:LLM_BASE_URL="https://api.deepseek.com"
$env:LLM_MODEL="deepseek-chat"
```

### 4. 运行项目

* **Web 数字人版：**

```bash
python app.py
```

启动后在浏览器访问 `http://localhost:5001` 即可体验。

* **命令行实时版：**

```bash
python realtime_analyzer.py
```

按终端提示选择启用的模态，按 `q` 键（预览窗口）或 `Ctrl+C`（终端）退出。