# RecoMart

RecoMart は、商品データをもとに似た商品やおすすめ商品を提案する Streamlit 製のWebアプリです。

## 主な機能

- CSVの商品データ読み込み
- 商品名、カテゴリ、価格、評価による検索・絞り込み
- 商品詳細とおすすめ理由の表示
- scikit-learn による類似商品検索
- KMeans と PCA による商品クラスタリング分析

## 起動方法

```bash
pip install -r requirements.txt
streamlit run app.py
```

## CSV項目

`sample_products.csv` と同じ形式で、以下の列を用意してください。

- `product_id`
- `name`
- `category`
- `price`
- `rating`
- `review_count`
- `description`
- `features`
- `image_url`
