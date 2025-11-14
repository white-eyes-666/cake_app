# main.py (または api/main.py)
from fastapi import FastAPI, UploadFile, File, HTTPException
import tensorflow as tf
from PIL import Image
import numpy as np
import io
# 学習時に使用したモデル： ResNet50のインポート
from keras.applications.resnet50 import preprocess_input 
from keras.models import load_model
# Grad-CAM機能の追加
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt

app = FastAPI()
MODEL_PATH = "best_cake_price_model_1031_05.keras" # モデルのファイル名

# モデルのロード
try:
    # Colabで作成したKerasモデルをロード
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    # モデルが見つからない、またはロードできない場合
    raise RuntimeError(f"モデルのロードに失敗しました: {e}")

@app.post("/predict_price")
async def predict_price(file: UploadFile = File(...)):
    # 1. 画像の読み込みと前処理（モデル作成時と全く同じ前処理を行う）
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image = image.resize((224, 224))  # 例: モデルの入力サイズにリサイズ
        image_array = np.expand_dims(np.array(image) / 255.0, axis=0) # 例: 正規化とバッチ次元追加
        processed_img = preprocess_input(image_batch)
        except Exception:
        raise HTTPException(status_code=400, detail="無効な画像ファイル形式です。")

    # 2. モデルによる予測
    prediction = model.predict(image_array)
    # モデルの出力（例: 予測価格の数値）を取得
    predicted_price = float(prediction[0][0]) # 価格が単一の数値として出力される場合

    # Grad-CAMの計算とヒートマップ画像の生成
    cam_image_pil = generate_grad_cam(model, image_array, target_layer)

    # PIL Imageをバイトデータに変換
    img_byte_arr = io.BytesIO()
    cam_image_pil.save(img_byte_arr, format='PNG') 
    encoded_img = base64.b64encode(img_byte_arr.getvalue()).decode('utf-8')

    # 3. 結果の返却
    #return {
    #    "filename": file.filename,
    #    "predicted_price": round(predicted_price, 2)
    #}
    return JSONResponse(content={
    "prediction": price_prediction,
    "heatmap_base64": encoded_img # エンコードした画像データを返す
    })