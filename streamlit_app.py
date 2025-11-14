# streamlit_app.py
import streamlit as st
import requests
import base64        # Base64デコード用 Grad-CAM画像の表示に使用
import io            # バイトデータを扱うため Grad-CAM画像の表示に使用

# デプロイ後にFastAPI APIの公開URLに置き換える
# ローカルテスト中は、自分のFastAPIサーバーのURLを指定
API_URL = "http://localhost:8000/predict_price" 

st.title("🎂 ケーキの価格を予測してみよう 🍰")

uploaded_file = st.file_uploader("ケーキの画像 (jpg, png, webp) をアップロードしてください", type=["jpg", "jpeg", "png","webp"])

if uploaded_file is not None:
    # 1. 処理中の画像を表示
    # アップロードされた画像を横に表示するためのコンテナ(UL画像とGrad-CAM画像を横並びに表示)
    col1, col2 = st.columns(2)

    with col1:
        st.image(uploaded_file, caption='アップロードされた画像', width=300)

    st.write("")
    
    if st.button("価格を予測する"):
        st.info("AIが予測中です...")
        
        # 2. FastAPIへ画像を送信
        # requestsライブラリを使用してPOSTリクエストを送る
        files = {'file': uploaded_file.getvalue()}
        try:
            response = requests.post(API_URL, files=files)
            
            # 3. レスポンスの処理
            if response.status_code == 200:
                result = response.json()
                # 予測価格の表示
                price = result.get("prediction")
                # price = result["predicted_price"]
                st.success(f"🎉 予測価格: ¥ {price:,.0f} (税込)")

                # --- Grad-CAMヒートマップの処理と表示 ---
                heatmap_base64 = result.get("heatmap_base64")
                
                if heatmap_base64:
                    # Base64文字列をデコードしてバイトデータに戻す
                    decoded_image_bytes = base64.b64decode(heatmap_base64)
                    
                    # Streamlitの2列目コンテナに画像を表示
                    with col2:
                        st.subheader("価格根拠 (Grad-CAM)")
                        st.image(decoded_image_bytes, caption='予測の根拠となった領域', width=300)
                        
                else:
                    st.warning("FastAPIからGrad-CAMデータが返されませんでした。")   
            else:
                st.error(f"APIサーバーでエラーが発生しました。ステータスコード: {response.status_code}")
                st.json(response.json())
                
        except requests.exceptions.ConnectionError:
            st.error("APIサーバーに接続できませんでした。FastAPIが起動しているか確認してください。")