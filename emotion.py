import cv2
import numpy as np
import onnxruntime as ort

class EmotionDetector:
    def __init__(self, model_path="models/emotion_model.onnx"):
        self.emotions = ['Neutral', 'Happy', 'Surprise', 'Sad', 'Angry', 'Disgust', 'Fear', 'Contempt']
        try:
            self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
            self.input_name = self.session.get_inputs()[0].name
        except Exception as e:
            print(f"Error loading ONNX model: {e}")
            self.session = None

    def predict(self, face_img):
        if self.session is None or face_img is None or face_img.size == 0:
            return None, 0.0

        try:
            # Preprocessing for emotion-ferplus-8.onnx
            # Model expects: 1x1x64x64 float32 grayscale image
            gray_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            resized_face = cv2.resize(gray_face, (64, 64))
            
            input_data = np.array(resized_face, dtype=np.float32)
            input_data = np.expand_dims(input_data, axis=0) # Add batch dimension
            input_data = np.expand_dims(input_data, axis=0) # Add channel dimension
            
            # Run inference
            raw_result = self.session.run(None, {self.input_name: input_data})[0]
            
            # Apply softmax to get probabilities
            probabilities = self.softmax(raw_result[0])
            
            max_idx = np.argmax(probabilities)
            emotion = self.emotions[max_idx]
            confidence = probabilities[max_idx]
            
            return emotion, confidence
        except Exception as e:
            # In case of any processing error, just return None
            return None, 0.0

    def softmax(self, x):
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum(axis=0)
