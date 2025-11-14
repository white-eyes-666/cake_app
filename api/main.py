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
import base64        # Base64デコード用 Grad-CAM画像の表示に使用
from fastapi.responses import JSONResponse

app = FastAPI()
MODEL_PATH = "best_cake_price_model_1031_05.keras" # モデルのファイル名

# --- 1. モデルのロード ---
try:
    # Colabで作成したKerasモデルをロード
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    # モデルが見つからない、またはロードできない場合
    raise RuntimeError(f"モデルのロードに失敗しました: {e}")

# --- 2. 画像の前処理関数 ---
# Colabでの学習時と全く同じ前処理をする
def preprocess_image(image_pil):
    """
    PIL Image を受け取り、モデル入力用のNumpy配列を返す。
    学習時の前処理に合わせて修正する。
    """
    try:
        #  チャンネル数を強制的に3チャンネル(RGB)に変換
        if image_pil.mode in ('RGBA', 'P'):
            # RGBA (4ch) や P (パレット) モードの場合、RGB (3ch) に変換
            image_pil = image_pil.convert('RGB')

        # ResNetのデフォルト入力サイズ (224x224) にリサイズ
        image_resized = image_pil.resize((224, 224))
        
        # PIL Image を numpy 配列に変換 (224, 224, 3)
        image_array = np.array(image_resized)
        
        # バッチ次元の追加 (1, 224, 224, 3)
        image_batch = np.expand_dims(image_array, axis=0)
        
        # (例1) もし学習時に /255.0 の正規化を使った場合
        # processed_img = image_batch / 255.0
        
        # 学習時にResNet 用の preprocess_input を使っている
        processed_img = preprocess_input(image_batch) 

        return processed_img
    
    except Exception as e:
        # 画像の前処理でエラーの場合
        raise RuntimeError(f"画像の前処理中にエラーが発生しました: {e}")

# --- 3. Grad-CAM 生成関数 ---
def get_grad_cam(model, img_array_preprocessed, last_conv_layer_name):
    """
    Grad-CAMヒートマップを生成する (回帰タスク用)
    """
    grad_model = tf.keras.models.Model(
        inputs=[model.inputs],
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        # last_conv_layer_output: 最後の畳み込み層の出力
        # preds: モデルの最終出力 (価格)
        last_conv_layer_output, preds = grad_model(img_array_preprocessed)
        # 回帰タスクなので、出力 (preds[0]) そのものに対する勾配を見る
        target_output = preds[0]
    
        # 予測価格に対する、最後の畳み込み層の勾配を計算
        grads = tape.gradient(target_output, last_conv_layer_output)
    
    # 重み付け (Global Average Pooling)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # 最後の畳み込み層の出力に、計算した重みを掛けて合計
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # ReLU と 正規化
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def superimposed_grad_cam(image_pil, heatmap):
    """
    元の画像 (PIL) とヒートマップ (Numpy) を重ねる
    """
    if image_pil.mode in ('RGBA', 'P'):
        image_pil = image_pil.convert('RGB')
    img = np.array(image_pil.resize((224, 224)))
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    superimposed_img = heatmap * 0.4 + img * 0.6
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
    
    return superimposed_img

@app.post("/predict_price")
async def predict_price(file: UploadFile = File(...)):
    try:
        # 1. 画像の読み込みと前処理（モデル作成時と全く同じ前処理を行う）
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image = image.resize((224, 224))  # 例: モデルの入力サイズにリサイズ
        image_array = np.expand_dims(np.array(image) / 255.0, axis=0) # 例: 正規化とバッチ次元追加
        processed_img = preprocess_input(image_array)

        if processed_img is None:
            raise ValueError("画像の前処理に失敗しました。")

        # 2. モデルによる予測
        prediction = model.predict(processed_img)
        # モデルの出力（例: 予測価格の数値）を取得
        predicted_price = float(prediction[0][0]) # 価格が単一の数値として出力される場合

        # 3. Grad-CAMの生成とBase64エンコード
        LAST_CONV_LAYER_NAME = 'conv5_block3_out' # モデルに合わせて定義してください

        # a. Grad-CAM計算
        heatmap = get_grad_cam(model, processed_img, LAST_CONV_LAYER_NAME)
        
        # b. 元画像 (PIL) とヒートマップを重ね合わせ
        # ※ superimposed_grad_camには、元のPIL Imageオブジェクトを渡す必要があります
        superimposed_image_pil = superimposed_grad_cam(processed_img, heatmap)
        
        # c. PIL Imageをバイトデータに変換し、Base64エンコード
        img_byte_arr = io.BytesIO()
        superimposed_image_pil.save(img_byte_arr, format='PNG') 
        encoded_img = base64.b64encode(img_byte_arr.getvalue()).decode('utf-8')

        # 3. 結果の返却
        #return {
        #    "filename": file.filename,
        #    "predicted_price": round(predicted_price, 2)
        #}
        return JSONResponse(content={
        "prediction": round(predicted_price, 0),
        "heatmap_base64": encoded_img # エンコードした画像データを返す
        })

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"処理中にエラーが発生しました: {e}"}
        )