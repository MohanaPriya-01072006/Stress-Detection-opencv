import os
import urllib.request

def download_model():
    model_dir = "models"
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    model_path = os.path.join(model_dir, "emotion_model.onnx")
    
    # URL for emotion-ferplus ONNX model which matches the requirement
    url = "https://github.com/onnx/models/raw/refs/heads/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
    
    if not os.path.exists(model_path):
        print(f"Downloading emotion model to {model_path}...")
        try:
            urllib.request.urlretrieve(url, model_path)
            print("Download complete.")
        except Exception as e:
            print(f"Failed to download model: {e}")
            print("Please manually download an ONNX emotion model and save it as models/emotion_model.onnx")
    else:
        print("Model already exists.")

if __name__ == "__main__":
    download_model()
