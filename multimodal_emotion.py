import numpy as np
import torch
import librosa
from deepface import DeepFace
from transformers import pipeline, WhisperProcessor, WhisperForConditionalGeneration


class MultiModalEmotionAnalyzer:
    """
    多模态情感分析器，支持人脸图像、文本、语音三个模态，
    具备在线自适应加权（BIM-TTA）和模态缺失处理能力。
    """

    UNIFIED_LABELS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
    LABEL_MAP = {
        'joy': 'happy', 'happiness': 'happy',
        'sadness': 'sad', 'sorrow': 'sad',
        'anger': 'angry', 'angry': 'angry',
        'fear': 'fear', 'afraid': 'fear',
        'surprise': 'surprise', 'shock': 'surprise',
        'disgust': 'disgust', 'disgusted': 'disgust',
        'neutral': 'neutral', 'none': 'neutral'
    }

    def __init__(self,
                 text_model_path="./model/local_emotion_model",
                 whisper_model_path="./model/whisper-small",
                 alpha=0.1):
        """
        :param text_model_path: 本地文本情绪模型路径
        :param whisper_model_path: 本地 Whisper 模型路径
        :param alpha: 在线自适应更新速率
        """
        # 加载文本情感模型（return_all_scores 以获得完整概率）
        self.text_classifier = pipeline(
            "text-classification",
            model=text_model_path,
            top_k=None,
            return_all_scores=True
        )

        # 加载 Whisper 语音识别模型
        print(f"加载 Whisper 模型 {whisper_model_path}...")
        self.whisper_processor = WhisperProcessor.from_pretrained(whisper_model_path)
        self.whisper_model = WhisperForConditionalGeneration.from_pretrained(whisper_model_path)
        self.whisper_model.config.forced_decoder_ids = None

        # 在线自适应参数
        self.alpha = alpha
        # 可靠性得分，初始均等
        self.reliability = {'image': 1.0, 'text': 1.0, 'audio': 1.0}

    # ----------------------------------------------------------------
    # 单模态特征提取（返回统一概率向量）
    # ----------------------------------------------------------------
    def _image_to_probs(self, img_path):
        """从人脸图像提取情感概率（7 维）"""
        result = DeepFace.analyze(
            img_path=img_path,
            actions=['emotion'],
            enforce_detection=False,
            silent=True
        )
        scores = result[0]['emotion']  # dict, e.g. {'angry': 10.0, ...}
        probs = np.array([scores[label] / 100.0 for label in self.UNIFIED_LABELS])
        probs = probs / probs.sum()  # 确保归一化
        return probs

    def _text_to_probs(self, text):
        """从文本获取情感概率，并映射到统一标签"""
        raw = self.text_classifier(text)
        # raw 是 list of list of dict，e.g. [[{'label':'joy','score':0.9},...]]
        # 提取成 dict
        if isinstance(raw[0], list):
            scores_dict = {item['label']: item['score'] for item in raw[0]}
        else:
            scores_dict = {item['label']: item['score'] for item in raw}

        probs = np.zeros(len(self.UNIFIED_LABELS))
        for label, score in scores_dict.items():
            mapped = self.LABEL_MAP.get(label, label)
            if mapped in self.UNIFIED_LABELS:
                idx = self.UNIFIED_LABELS.index(mapped)
                probs[idx] += score  # 若多个原始标签映射到同一统一标签，则累加
        # 归一化
        total = probs.sum()
        if total > 0:
            probs = probs / total
        else:
            probs = np.ones(len(self.UNIFIED_LABELS)) / len(self.UNIFIED_LABELS)
        return probs

    def _audio_to_text(self, audio_path):
        """Whisper 语音转文字"""
        audio_data, sr = librosa.load(audio_path, sr=16000)
        inputs = self.whisper_processor(audio_data, sampling_rate=16000, return_tensors="pt").input_features
        with torch.no_grad():
            pred_ids = self.whisper_model.generate(inputs)
        text = self.whisper_processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
        return text

    # ----------------------------------------------------------------
    # 贝叶斯融合 + 在线自适应
    # ----------------------------------------------------------------
    def analyze(self, img_path=None, text=None, audio_path=None):
        """
        多模态情感融合接口，三个模态均可空缺。
        返回融合后的概率向量 (7,) 和主导情绪。
        """
        available_modes = []
        prob_dict = {}

        # 1. 获取各可用模态的概率向量
        if img_path is not None:
            try:
                prob_dict['image'] = self._image_to_probs(img_path)
                available_modes.append('image')
            except Exception as e:
                print(f"Warning: image processing failed ({e})")

        if text is not None:
            try:
                prob_dict['text'] = self._text_to_probs(text)
                available_modes.append('text')
            except Exception as e:
                print(f"Warning: text processing failed ({e})")

        if audio_path is not None:
            try:
                transcribed = self._audio_to_text(audio_path)
                print(f"[语音转录] {transcribed}")
                prob_dict['audio'] = self._text_to_probs(transcribed)
                available_modes.append('audio')
            except Exception as e:
                print(f"Warning: audio processing failed ({e})")

        if not available_modes:
            raise RuntimeError("No valid modality provided.")

        # 2. 计算当前权重（基于已存储的可靠性得分）
        raw_weights = {m: self.reliability[m] for m in available_modes}
        total_w = sum(raw_weights.values())
        weights = {m: w / total_w for m, w in raw_weights.items()}

        # 3. 对数空间加权融合
        log_prior = np.log(1.0 / len(self.UNIFIED_LABELS))
        log_posterior = np.full(len(self.UNIFIED_LABELS), log_prior)
        for mode in available_modes:
            log_prob = np.log(np.clip(prob_dict[mode], 1e-8, 1.0))
            log_posterior += weights[mode] * (log_prob - log_prior)  # 去除先验的重复计算
        fused_probs = np.exp(log_posterior - log_posterior.max())  # 数值稳定
        fused_probs = fused_probs / fused_probs.sum()

        # 4. 在线自适应更新可靠性得分（BIM‑TTA）
        for mode in available_modes:
            c_m = np.max(prob_dict[mode])  # 置信度
            # 计算 KL 散度
            kl = np.sum(prob_dict[mode] * np.log(np.clip(prob_dict[mode], 1e-8, 1.0) / np.clip(fused_probs, 1e-8, 1.0)))
            sim_m = 1.0 / (1.0 + kl)  # 相似度 (0~1)
            # 指数移动平均更新
            self.reliability[mode] = (1 - self.alpha) * self.reliability[mode] + self.alpha * (c_m * sim_m)

        # 5. 结果整理
        dominant_idx = np.argmax(fused_probs)
        dominant_emotion = self.UNIFIED_LABELS[dominant_idx]
        emotion_scores = {label: round(prob * 100, 2) for label, prob in zip(self.UNIFIED_LABELS, fused_probs)}

        return {
            'emotion_scores': emotion_scores,
            'dominant_emotion': dominant_emotion,
            'modality_weights': {m: round(w, 4) for m, w in weights.items()},
            'reliability': {m: round(r, 4) for m, r in self.reliability.items()}
        }

#
# # ================= 使用示例 =================
# if __name__ == "__main__":
#     analyzer = MultiModalEmotionAnalyzer()
#
#     # 示例 1：全模态
#     res = analyzer.analyze(
#         img_path="happy.jpg",
#         text="I am so happy today!",
#         audio_path="test/人声-中文-祝您生日快乐(祝您生日快乐)_爱给网_aigei_com.wav"
#     )
#     print("情绪概率(%):", res['emotion_scores'])
#     print("主导情绪:", res['dominant_emotion'])
#     print("模态权重:", res['modality_weights'])
#     print("可靠性:", res['reliability'])
#
#     # 示例 2：缺失图像（仅文本+语音）
#     res2 = analyzer.analyze(
#         text="This is really frustrating.",
#         audio_path="test/人声-中文-祝您生日快乐(祝您生日快乐)_爱给网_aigei_com.wav"
#     )
#     print("\n缺失图像时:", res2['dominant_emotion'], res2['emotion_scores'])
#
#     # 示例 3：仅文本
#     res3 = analyzer.analyze(text="I feel neutral about it.")
#     print("\n仅文本:", res3['dominant_emotion'])