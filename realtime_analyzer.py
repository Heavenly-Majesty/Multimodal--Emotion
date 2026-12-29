import queue
import threading
import time
import sys
import cv2
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write
from multimodal_emotion import MultiModalEmotionAnalyzer  # 你已有的融合类


class RealtimeMultimodalAnalyzer:
    def __init__(self,
                 image_interval=5.0,  # 图像分析间隔（秒）
                 audio_duration=5.0,  # 每段音频时长（秒）
                 sample_rate=16000):
        self.analyzer = MultiModalEmotionAnalyzer()
        self.image_interval = image_interval
        self.audio_duration = audio_duration
        self.sample_rate = sample_rate

        # 线程间通信队列（只有启用的模态才会有线程向里面放数据）
        self.image_queue = queue.Queue(maxsize=2)
        self.audio_queue = queue.Queue(maxsize=2)
        self.text_queue = queue.Queue(maxsize=5)

        # 用户最终选择的启用模态（启动时确定）
        self.enable_image = False
        self.enable_audio = False
        self.enable_text = False  # 如果需要也可控制，这里默认开启

        self.running = False

    # ------------------------------------------------------------
    # 设备检测 + 用户选择询问
    # ------------------------------------------------------------
    def _check_devices(self):
        """检测设备是否物理存在，返回 (camera_available, mic_available)"""
        cam_ok = False
        mic_ok = False

        # 检测摄像头
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            cam_ok = True
            cap.release()
        else:
            print("⚠️ 未检测到摄像头")

        # 检测麦克风
        try:
            devices = sd.query_devices()
            input_devices = [d for d in devices if d['max_input_channels'] > 0]
            if input_devices:
                mic_ok = True
        except Exception as e:
            print(f"⚠️ 音频设备检测失败: {e}")

        return cam_ok, mic_ok

    def _ask_user_choice(self, cam_available, mic_available):
        """根据设备可用性询问用户是否启用"""
        print("\n--- 模态选择 ---")

        # 摄像头
        if cam_available:
            choice = input("是否启用摄像头？(y/n): ").strip().lower()
            self.enable_image = choice == 'y'
        else:
            print("摄像头不可用，自动禁用")
            self.enable_image = False

        # 麦克风
        if mic_available:
            choice = input("是否启用麦克风？(y/n): ").strip().lower()
            self.enable_audio = choice == 'y'
        else:
            print("麦克风不可用，自动禁用")
            self.enable_audio = False

        # 文本：默认总是启用（键盘输入无额外算力负担）
        self.enable_text = True
        print(f"文本输入：始终启用\n")

    # ------------------------------------------------------------
    # 采集线程（仅当对应模态启用时才会运行）
    # ------------------------------------------------------------
    def _image_capture_thread(self):
        """持续从摄像头抓取图像"""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ 无法打开摄像头，图像模态禁用")
            self.enable_image = False
            return

        last_capture = time.time()
        while self.running:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.1)
                continue

            now = time.time()
            if now - last_capture >= self.image_interval:
                temp_path = f"./picture/temp_img_{now:.0f}.jpg"
                cv2.imwrite(temp_path, frame)
                try:
                    self.image_queue.put_nowait(temp_path)
                except queue.Full:
                    # 丢弃旧帧，防止堆积
                    pass
                last_capture = now

            # 显示预览，按 q 键退出
            cv2.imshow('Real-time Face (press q to quit)', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.running = False
                break

        cap.release()
        cv2.destroyAllWindows()

    def _audio_capture_thread(self):
        """持续录音并放入队列"""
        while self.running:
            try:
                audio = sd.rec(int(self.audio_duration * self.sample_rate),
                               samplerate=self.sample_rate,
                               channels=1, dtype='int16')
                sd.wait()
            except Exception as e:
                print(f"录音错误: {e}")
                time.sleep(0.5)
                continue

            temp_path = f"./audio/temp_audio_{time.time():.0f}.wav"
            write(temp_path, self.sample_rate, audio)
            try:
                self.audio_queue.put_nowait(temp_path)
            except queue.Full:
                pass

    def _text_capture_thread(self):
        """从标准输入读取文本（按回车发送）"""
        while self.running:
            try:
                text = sys.stdin.readline().strip()
                if text:
                    try:
                        self.text_queue.put_nowait(text)
                    except queue.Full:
                        pass
            except EOFError:
                time.sleep(1)

    # ------------------------------------------------------------
    # 主处理循环
    # ------------------------------------------------------------
    def _process_loop(self):
        latest_image = None
        latest_audio = None
        latest_text = None

        while self.running:
            # 从各个队列取出最新数据（非阻塞）
            try:
                while True:
                    img_path = self.image_queue.get_nowait()
                    latest_image = img_path
            except queue.Empty:
                pass

            try:
                while True:
                    aud_path = self.audio_queue.get_nowait()
                    latest_audio = aud_path
            except queue.Empty:
                pass

            try:
                while True:
                    txt = self.text_queue.get_nowait()
                    latest_text = txt
            except queue.Empty:
                pass

            # 只要有任一可用模态的新数据，就进行分析
            if latest_image or latest_audio or latest_text:
                res = self.analyzer.analyze(
                    img_path=latest_image,
                    audio_path=latest_audio,
                    text=latest_text
                )
                # 注意：文本分析后不一定清空，但为了避免重复分析同一句话，
                # 这里简单将 latest_text 置 None，你也可以保留让多次融合
                latest_text = None

                # 打印结果
                print(f"\n[⏱️ {time.strftime('%H:%M:%S')}] 主导情绪: {res['dominant_emotion']}")
                print(f"  概率: { {k: f'{v:.1f}%' for k, v in res['emotion_scores'].items()} }")
                print(f"  模态权重: {res['modality_weights']}")
                print(f"  可靠性: {res['reliability']}")

            time.sleep(0.2)  # 控制主循环频率

    # ------------------------------------------------------------
    # 启动入口
    # ------------------------------------------------------------
    def start(self):
        # 1. 检测设备
        cam_ok, mic_ok = self._check_devices()

        # 2. 询问用户是否使用
        self._ask_user_choice(cam_ok, mic_ok)

        # 3. 至少有一个模态可用才继续，否则退出
        if not (self.enable_image or self.enable_audio or self.enable_text):
            print("❌ 没有启用任何模态，退出。")
            return

        self.running = True

        # 启动对应的采集线程
        threads = []
        if self.enable_image:
            t = threading.Thread(target=self._image_capture_thread, daemon=True)
            t.start()
            threads.append(t)
        if self.enable_audio:
            t = threading.Thread(target=self._audio_capture_thread, daemon=True)
            t.start()
            threads.append(t)
        if self.enable_text:
            t = threading.Thread(target=self._text_capture_thread, daemon=True)
            t.start()
            threads.append(t)

        print("🚀 实时多模态情感分析已启动 (启用模态: "
              f"{'图像' if self.enable_image else ''}"
              f"{' 语音' if self.enable_audio else ''}"
              f"{' 文本' if self.enable_text else ''} )")
        print("按 Ctrl+C 可安全退出...")

        try:
            self._process_loop()
        except KeyboardInterrupt:
            pass
        finally:
            self.running = False
            for t in threads:
                t.join(timeout=1)
            print("🛑 系统已停止")


if __name__ == "__main__":
    realtime = RealtimeMultimodalAnalyzer()
    realtime.start()