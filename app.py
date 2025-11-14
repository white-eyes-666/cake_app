import streamlit as st
from keras.models import load_model
# from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
# 学習時に使用したモデル： ResNet50のインポート
# from tensorflow.keras.applications.resnet50 import preprocess_input
from keras.applications.resnet50 import preprocess_input 
# Grad-CAM機能の追加
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt

# --- 1. 基本設定 ---
st.set_page_config(page_title="ケーキの価格予測", page_icon="🎂")
st.title("🎂 ケーキの価格予測")

# --- 2. モデルの読み込み ---
# @st.cache_resourceでモデル読み込みをキャッシュし、高速化
@st.cache_resource
def load_trained_model():
    try:
        # Keras 3.x の .keras 形式のモデルを読み込む
        model = load_model('best_cake_price_model_1031_05.keras')
        return model
    except Exception as e:
        st.error(f"モデルの読み込みに失敗しました: {e}")
        return None

model = load_trained_model()

# モデル構造の表示（デバッグ用）
if model:
    print(model.summary()) # または model.summary()

# --- 3. 画像の前処理関数 ---
# (重要！) この関数は、Colabでの学習時と「全く同じ」前処理にする必要があります。
def preprocess_image(image_pil):
    """
    PIL Image を受け取り、モデル入力用のNumpy配列を返す。
    学習時の前処理に合わせて修正する。
    """
    try:
        #  チャンネル数を強制的に3チャンネル(RGB)に変換する処理を追加
        if image_pil.mode in ('RGBA', 'P'):
            # RGBA (4ch) や P (パレット) モードの場合、RGB (3ch) に変換
            image_pil = image_pil.convert('RGB')

        # 例: ResNetのデフォルト入力サイズ (224x224) にリサイズ
        image_resized = image_pil.resize((224, 224))
        
        # PIL Image を numpy 配列に変換 (224, 224, 3)
        image_array = np.array(image_resized)
        
        # バッチ次元の追加 (1, 224, 224, 3)
        image_batch = np.expand_dims(image_array, axis=0)
        
        # (例1) もし学習時に /255.0 の正規化を使った場合
        # processed_img = image_batch / 255.0
        
        # (例2) もし学習時に ResNet 用の preprocess_input を使った場合
        processed_img = preprocess_input(image_batch) 

        # (例3) もし学習時に何も正規化しなかった場合 (非推奨)
        # processed_img = image_batch.astype(np.float32)

        return processed_img
    
    except Exception as e:
        st.error(f"画像の前処理中にエラーが発生しました: {e}")
        return None

# --- Grad-CAM 生成関数 ---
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

# --- 4. メイン画面 ---
uploaded_file = st.file_uploader("ケーキの画像 (jpg, png, webp) をアップロードしてください", type=["jpg", "jpeg", "png","webp"])

if uploaded_file is not None and model is not None:
    # 画像表示
    image = Image.open(uploaded_file)
    # st.image(image, caption='アップロードされた画像', use_container_width=True)
    st.image(image, caption='アップロードされた画像', width=400)
    
    # 予測ボタン
    if st.button('価格を予測する'):
        with st.spinner('AIが予測中です...'):
            # 1. 前処理
            processed_img = preprocess_image(image)
            
            if processed_img is not None:
                # 2. 予測実行
                prediction = model.predict(processed_img)
                predicted_price = prediction[0][0]
                
                # (もし対数(log)で予測した場合) 元に戻す
                # predicted_price = np.exp(predicted_price)
                
                # 3. 結果表示
                st.success(f"予測価格 (目安): {predicted_price:.0f} 円")
                st.info(f"（注意: このAIの予測は平均して±{int(100)}円程度の誤差を含む可能性があります。）")
                # MAEが改善したら、ここの 400 を更新してください

# --- 3. Grad-CAMの生成と表示 ---
                try:
                    # (重要！) ResNet50の最後の畳み込み層の名前
                    # モデルによって名前が異なる。model.summary()で要確認。
                    # ResNet50: 'conv5_block3_out'
                    # ResNet101: 'conv5_block3_out' (または類似の名前)
                    LAST_CONV_LAYER_NAME = 'conv5_block3_out' 
                    
                    heatmap = get_grad_cam(model, processed_img, LAST_CONV_LAYER_NAME)
                    
                    superimposed_image = superimposed_grad_cam(image, heatmap)
                    
                    st.subheader("AIが注目した部分 (Grad-CAM)")
                    # st.image(superimposed_image, caption="価格予測の根拠となった領域 (ヒートマップ)", use_container_width=True)
                    st.image(superimposed_image, caption="価格予測の根拠となった領域 (ヒートマップ)", width=300)

                except Exception as e:
                    st.warning(f"Grad-CAMの生成に失敗しました: {e}")
                    st.info("モデル構造（最後の畳み込み層の名前）がGrad-CAMのコードと一致しているか確認してください。")

else:
    st.info("モデルの読み込みに失敗したか、画像がアップロードされていません。")