# app.py
import base64
import io
import os
import time
import numpy as np
import cv2
import requests
from flask import Flask, render_template
from flask_socketio import SocketIO, emit
from multimodal_emotion import MultiModalEmotionAnalyzer
from scipy.io.wavfile import read as wav_read

app = Flask(__name__)
app.config['SECRET_KEY'] = 'secret!'
socketio = SocketIO(app, cors_allowed_origins="*")

analyzer = MultiModalEmotionAnalyzer()

LLM_API_KEY = os.environ.get("LLM_API_KEY", "")            # 你的 DeepSeek API Key
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "")   # DeepSeek 官方地址
LLM_MODEL = os.environ.get("LLM_MODEL", "")  # 可用的 chat 模型

def generate_reply(user_text, emotion):
    if not LLM_API_KEY or not user_text:
        print("[LLM] 警告：缺少 API Key 或用户文本，跳过回复")
        return None
    try:
        headers = {
            "Authorization": f"Bearer {LLM_API_KEY}",
            "Content-Type": "application/json"
        }
        prompt = (
            f"用户说：“{user_text}”。当前检测到的情绪是{emotion}。"
            f"请用中文写一句简短的共情回复（15字以内），语气要符合用户的情绪。"
        )
        payload = {
            "model": LLM_MODEL,
            "messages": [
                {"role": "system", "content": "你是一个贴心的情感助手，回复务必简短温柔。"},
                {"role": "user", "content": prompt}
            ],
            "max_tokens": 50,
            "temperature": 0.7
        }
        base_url = LLM_BASE_URL.rstrip('/')
        print(f"[LLM] 正在请求: {base_url}/v1/chat/completions")
        print(f"[LLM] 模型: {LLM_MODEL}, Key后4位: ...{LLM_API_KEY[-4:] if len(LLM_API_KEY)>4 else ''}")
        resp = requests.post(
            f"{base_url}/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=10
        )
        print(f"[LLM] 响应状态码: {resp.status_code}")
        resp.raise_for_status()
        data = resp.json()
        reply = data["choices"][0]["message"]["content"].strip().replace('"', '')
        print(f"[LLM] 获取回复: {reply}")
        return reply
    except requests.exceptions.Timeout:
        print("[LLM] 错误：请求超时")
    except requests.exceptions.HTTPError as e:
        print(f"[LLM] HTTP错误: {e.response.status_code} - {e.response.text[:200]}")
    except Exception as e:
        print(f"[LLM] 未知异常: {type(e).__name__} - {e}")
    return None   # 失败返回 None

def generate_and_send_reply(text, emotion):
    try:
        with app.app_context():
            reply = generate_reply(text, emotion)
            if reply:
                socketio.emit('reply_text', {'text': reply})
            else:
                # 即使失败也推送一条消息，让前端不再“思考中”
                socketio.emit('reply_text', {'text': '😵 智能回复暂时不可用，请稍后再试'})
    except Exception as e:
        print(f"[后台任务] emit 失败: {e}")
        # 再次尝试简单推送
        try:
            socketio.emit('reply_text', {'text': '系统忙，请稍后'})
        except:
            pass

# 全局存储最新数据（也可每次请求都直接分析）
latest = {
    'image': None,    # numpy array (BGR)
    'audio': None,    # numpy array (int16)
    'text': None
}

@app.route('/')
def index():
    return render_template('digital_human2.html')

# 接收视频帧（前端定时发送 base64 编码的 JPEG）
@socketio.on('video_frame')
def handle_video_frame(data):
    try:
        # data 是字符串，形如 "data:image/jpeg;base64,...."
        header, encoded = data.split(',', 1)
        img_bytes = base64.b64decode(encoded)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        latest['image'] = frame
    except Exception as e:
        print(f"图像解析错误: {e}")

# 接收音频数据（前端录制一段后发送 WAV 文件的 base64）
@socketio.on('audio_data')
def handle_audio_data(data):
    try:
        header, encoded = data.split(',', 1)
        audio_bytes = base64.b64decode(encoded)
        # scipy 的 wav read 可以从内存读取
        buffer = io.BytesIO(audio_bytes)
        sample_rate, audio_np = wav_read(buffer)
        # audio_np 是 (N,1) 或 (N,) 的 int16
        if audio_np.ndim > 1:
            audio_np = audio_np[:, 0]  # 取单声道
        latest['audio'] = audio_np.astype(np.int16)
    except Exception as e:
        print(f"音频解析错误: {e}")

# 接收文本
@socketio.on('text_input')
def handle_text(data):
    latest['text'] = data['text']
    # 收到文本立即触发一次分析（异步）
    trigger_analysis()

def trigger_analysis():
    # 准备可能为 None 的模态
    img_path = None
    aud_path = None
    if latest['image'] is not None:
        # 临时保存图像（analyzer 需要文件路径）
        temp_img = f"./picture/temp_img_{time.time()}.jpg"
        cv2.imwrite(temp_img, latest['image'])
        img_path = temp_img
    if latest['audio'] is not None:
        temp_aud = f"./audio/temp_aud_{time.time()}.wav"
        # 保存音频文件
        from scipy.io.wavfile import write
        write(temp_aud, 16000, latest['audio'])
        aud_path = temp_aud


    # 调用多模态分析
    try:
        res = analyzer.analyze(
            img_path=img_path,
            audio_path=aud_path,
            text=latest.get('text')
        )
        # 清理临时文件（可选）
        import os
        if img_path: os.remove(img_path)
        if aud_path: os.remove(aud_path)

        # 发送分析结果给前端
        socketio.emit('emotion_result', {
            'dominant_emotion': res['dominant_emotion'],
            'scores': {k: round(v, 1) for k, v in res['emotion_scores'].items()},
            'weights': res['modality_weights'],
            'reliability': res['reliability']
        })
        if latest.get('text'):
            text_snapshot = latest['text']  # 保存当前文本
            emotion_snapshot = res['dominant_emotion']
            socketio.start_background_task(generate_and_send_reply, text_snapshot, emotion_snapshot)
    except Exception as e:
        print(f"分析错误: {e}")


if __name__ == '__main__':
    if not LLM_API_KEY:
        print("⚠️ 未设置 LLM_API_KEY 环境变量，智能回复功能将不可用")
    socketio.run(app, host='0.0.0.0', port=5001, debug=True, allow_unsafe_werkzeug=True)