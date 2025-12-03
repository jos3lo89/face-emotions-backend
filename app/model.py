import torch
from transformers import AutoModelForImageClassification, AutoImageProcessor
import numpy as np
import cv2
import os

MODEL_DIR = os.path.join("models", "facial_emotions_image_detection")

EMOTIONS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral"
]


class EmotionModel:
    def __init__(self):
        print("Cargando modelo PyTorch desde:", MODEL_DIR)

        self.processor = AutoImageProcessor.from_pretrained(MODEL_DIR)
        self.model = AutoModelForImageClassification.from_pretrained(MODEL_DIR)
        self.model.eval()

        print("Modelo cargado correctamente.")

    def predict(self, image_bytes: bytes):
        # Convertir bytes a imagen
        np_img = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

        if img is None:
            raise ValueError("No se pudo decodificar la imagen")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Preprocesamiento automático del modelo
        inputs = self.processor(images=img, return_tensors="pt")

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)[0]

        pred_idx = int(torch.argmax(probs))
        emotion = EMOTIONS[pred_idx]

        # Convertimos las probabilidades a un dict
        probs_dict = {
            EMOTIONS[i]: float(probs[i])
            for i in range(len(EMOTIONS))
        }

        return {
            "emotion": emotion,
            "probabilities": probs_dict
        }
