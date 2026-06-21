from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


APP_TITLE = "RecoMart"
DATA_PATH = Path("sample_products.csv")
REQUIRED_COLUMNS = {
    "product_id",
    "name",
    "category",
    "price",
    "rating",
    "review_count",
    "description",
    "features",
    "image_url",
}


st.set_page_config(page_title=APP_TITLE, page_icon="🛍️", layout="wide")


def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --primary: #2563eb;
            --ink: #111827;
            --muted: #6b7280;
            --line: #dbe3ef;
            --soft: #f6f9ff;
            --violet: #8b5cf6;
            --green: #22c55e;
            --orange: #f59e0b;
        }

        .stApp {
            background: linear-gradient(180deg, #f8fbff 0%, #ffffff 42%, #f7f9fc 100%);
            color: var(--ink);
        }

        [data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid #e5eaf2;
        }

        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2rem;
            max-width: 1420px;
        }

        h1, h2, h3 {
            letter-spacing: 0;
        }

        .hero {
            position: relative;
            overflow: hidden;
            border: 1px solid #e5eaf2;
            border-radius: 8px;
            padding: 42px 48px;
            min-height: 238px;
            background:
                radial-gradient(circle at 86% 15%, rgba(255,255,255,.45) 0 80px, transparent 82px),
                radial-gradient(circle at 76% 108%, rgba(255,255,255,.40) 0 92px, transparent 94px),
                linear-gradient(110deg, #eaf5ff 0%, #eef5ff 48%, #ddd4ff 100%);
            box-shadow: 0 14px 34px rgba(37, 99, 235, .10);
        }

        .hero::after {
            content: "";
            position: absolute;
            right: 24px;
            top: 60px;
            width: 140px;
            height: 140px;
            opacity: .55;
            background-image: radial-gradient(#ffffff 2px, transparent 2px);
            background-size: 18px 18px;
            transform: rotate(12deg);
        }

        .hero-badge {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 8px 14px;
            border-radius: 999px;
            background: rgba(219, 234, 254, .86);
            color: #1d4ed8;
            font-weight: 700;
            font-size: 15px;
            margin-bottom: 16px;
        }

        .hero h1 {
            font-size: clamp(48px, 6vw, 76px);
            margin: 0 0 10px;
            line-height: 1;
        }

        .hero p {
            color: #374151;
            font-size: 17px;
            line-height: 1.8;
            max-width: 680px;
            margin: 0;
        }

        .page-header {
            display: flex;
            align-items: center;
            gap: 24px;
            border: 1px solid #e5eaf2;
            border-radius: 8px;
            padding: 28px 34px;
            margin-bottom: 18px;
            background:
                radial-gradient(circle at 86% 48%, rgba(255,255,255,.45) 0 58px, transparent 60px),
                linear-gradient(110deg, #eaf5ff 0%, #eef5ff 48%, #ddd4ff 100%);
            box-shadow: 0 12px 28px rgba(37, 99, 235, .08);
        }

        .brand {
            font-size: 38px;
            line-height: 1;
            font-weight: 800;
        }

        .divider {
            width: 1px;
            height: 58px;
            background: #cbd5e1;
        }

        .eyebrow {
            color: #2563eb;
            font-weight: 800;
            font-size: 14px;
        }

        .muted {
            color: var(--muted);
        }

        .panel {
            border: 1px solid #e5eaf2;
            border-radius: 8px;
            background: rgba(255,255,255,.94);
            box-shadow: 0 10px 25px rgba(15, 23, 42, .06);
            padding: 24px;
            height: 100%;
        }

        .step {
            border: 1px solid #dce5f2;
            border-radius: 8px;
            background: #ffffff;
            padding: 16px 20px;
            margin: 12px 0;
            box-shadow: 0 8px 18px rgba(15, 23, 42, .05);
        }

        .step-num {
            display: inline-flex;
            width: 30px;
            height: 30px;
            align-items: center;
            justify-content: center;
            border-radius: 999px;
            margin-right: 12px;
            background: var(--primary);
            color: white;
            font-weight: 800;
        }

        .feature-card, .product-card, .metric-card {
            border: 1px solid #e5eaf2;
            border-radius: 8px;
            background: #ffffff;
            box-shadow: 0 10px 22px rgba(15, 23, 42, .06);
            padding: 20px;
            height: 100%;
        }

        .product-card img {
            width: 100%;
            aspect-ratio: 1.2 / 1;
            object-fit: cover;
            border-radius: 8px;
            background: #f1f5f9;
        }

        .tag {
            display: inline-flex;
            padding: 4px 10px;
            border-radius: 999px;
            background: #eef2ff;
            color: #4f46e5;
            border: 1px solid #c7d2fe;
            font-size: 13px;
            font-weight: 700;
        }

        .price {
            font-size: 26px;
            font-weight: 800;
            margin: 6px 0;
        }

        .stars {
            color: var(--orange);
            letter-spacing: 1px;
            white-space: nowrap;
        }

        .reason {
            border-left: 4px solid var(--primary);
            background: #f8fbff;
            padding: 12px 14px;
            border-radius: 6px;
            color: #374151;
        }

        .comparison-table [data-testid="stDataFrame"] {
            border: 1px solid #e5eaf2;
            border-radius: 8px;
        }

        .stButton > button {
            border-radius: 7px;
            font-weight: 800;
            min-height: 42px;
        }

        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #2563eb, #0b5cff);
        }

        @media (max-width: 760px) {
            .hero {
                padding: 30px 24px;
            }
            .page-header {
                align-items: flex-start;
                flex-direction: column;
                gap: 12px;
            }
            .divider {
                display: none;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_sample_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def normalize_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"CSVに必要な列が不足しています: {', '.join(sorted(missing))}")

    df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0).astype(int)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(0.0)
    df["review_count"] = pd.to_numeric(df["review_count"], errors="coerce").fillna(0).astype(int)
    for column in ["product_id", "name", "category", "description", "features", "image_url"]:
        df[column] = df[column].fillna("").astype(str)
    df["ml_text"] = df["description"] + " " + df["features"]
    return df


@st.cache_resource(show_spinner=False)
def build_feature_model(df: pd.DataFrame):
    feature_df = df[["price", "rating", "review_count", "category", "ml_text"]]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["price", "rating", "review_count"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["category"]),
            ("text", TfidfVectorizer(token_pattern=r"(?u)\b\w+\b"), "ml_text"),
        ]
    )
    matrix = preprocessor.fit_transform(feature_df)
    neighbor_count = min(len(df), 6)
    nn = NearestNeighbors(n_neighbors=neighbor_count, metric="cosine")
    nn.fit(matrix)
    return preprocessor, matrix, nn


def ensure_state() -> None:
    st.session_state.setdefault("page", "トップ")
    st.session_state.setdefault("selected_product_id", None)
    st.session_state.setdefault("compare_ids", [])
    st.session_state.setdefault("data_source", "sample")


def get_products() -> pd.DataFrame:
    if "products" not in st.session_state:
        st.session_state.products = normalize_data(load_sample_data())
    return st.session_state.products


def set_products(df: pd.DataFrame, source: str) -> None:
    st.session_state.products = normalize_data(df)
    st.session_state.data_source = source
    st.session_state.selected_product_id = st.session_state.products.iloc[0]["product_id"]
    st.session_state.compare_ids = [st.session_state.selected_product_id]


def navigate(page: str, product_id: str | None = None) -> None:
    st.session_state.page = page
    if product_id is not None:
        st.session_state.selected_product_id = product_id
        if product_id not in st.session_state.compare_ids:
            st.session_state.compare_ids = [product_id]


def yen(value: int | float) -> str:
    return f"¥{int(value):,}"


def stars(rating: float) -> str:
    full = int(round(rating))
    return "★" * full + "☆" * max(0, 5 - full)


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="page-header">
            <div class="brand">RecoMart</div>
            <div class="divider"></div>
            <div>
                <h2 style="margin:0 0 6px;">{title}</h2>
                <div class="muted">{subtitle}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def product_by_id(df: pd.DataFrame, product_id: str) -> pd.Series:
    return df.loc[df["product_id"] == product_id].iloc[0]


def shared_feature_count(a: pd.Series, b: pd.Series) -> int:
    a_features = {x.strip() for x in a["features"].split(";") if x.strip()}
    b_features = {x.strip() for x in b["features"].split(";") if x.strip()}
    return len(a_features & b_features)


def recommendation_reason(base: pd.Series, item: pd.Series, score: float) -> str:
    reasons: list[str] = []
    if base["category"] == item["category"]:
        reasons.append("同じカテゴリ")
    if abs(base["price"] - item["price"]) <= max(base["price"] * 0.35, 3000):
        reasons.append("価格帯が近い")
    if abs(base["rating"] - item["rating"]) <= 0.3:
        reasons.append("評価が近い")
    common = shared_feature_count(base, item)
    if common:
        reasons.append(f"共通機能が{common}個")
    if not reasons:
        reasons.append("説明文や特徴の傾向が近い")
    return f"{'、'.join(reasons)}ためおすすめです。類似度は{score:.0%}です。"


def similar_products(df: pd.DataFrame, product_id: str, limit: int = 5) -> pd.DataFrame:
    _, matrix, nn = build_feature_model(df)
    index = int(df.index[df["product_id"] == product_id][0])
    distances, indices = nn.kneighbors(matrix[index], n_neighbors=min(len(df), limit + 1))
    rows = []
    for distance, neighbor_index in zip(distances[0], indices[0]):
        if neighbor_index == index:
            continue
        item = df.iloc[neighbor_index].copy()
        item["similarity"] = max(0.0, 1.0 - float(distance))
        item["reason"] = recommendation_reason(df.iloc[index], item, item["similarity"])
        rows.append(item)
    return pd.DataFrame(rows).head(limit)


def product_card(product: pd.Series, show_reason: bool = False) -> None:
    st.markdown('<div class="product-card">', unsafe_allow_html=True)
    cols = st.columns([0.9, 1.25], gap="large")
    with cols[0]:
        st.image(product["image_url"], use_container_width=True)
    with cols[1]:
        st.markdown(f'<span class="tag">{product["category"]}</span>', unsafe_allow_html=True)
        st.markdown(f"### {product['name']}")
        st.markdown(f'<div class="price">{yen(product["price"])}</div>', unsafe_allow_html=True)
        st.markdown(
            f'<span class="stars">{stars(product["rating"])}</span> '
            f'{product["rating"]:.1f}（{int(product["review_count"])}件）',
            unsafe_allow_html=True,
        )
        st.caption(product["description"])
        if show_reason and "reason" in product:
            st.markdown(f'<div class="reason">{product["reason"]}</div>', unsafe_allow_html=True)
        detail_key = f"detail_{product['product_id']}_{show_reason}"
        if st.button("詳細を見る", key=detail_key, use_container_width=True):
            navigate("商品詳細", product["product_id"])
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


def render_top() -> None:
    st.markdown(
        """
        <div class="hero">
            <div class="hero-badge">scikit-learn × Streamlit</div>
            <h1>RecoMart</h1>
            <p>気になる商品を選ぶだけで、価格・評価・カテゴリなどの特徴が近い商品をAIが見つけておすすめする商品探索アプリです。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    left, right = st.columns([0.9, 1.1], gap="large")
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("商品データを読み込む")
        st.caption("商品情報を含むCSVファイルをアップロードしてください。サンプルデータでもすぐに試せます。")
        uploaded = st.file_uploader("CSVファイル", type=["csv"], label_visibility="collapsed")
        if uploaded is not None:
            try:
                set_products(pd.read_csv(uploaded), uploaded.name)
                st.success("CSVを読み込みました。")
            except Exception as exc:
                st.error(str(exc))
        if st.button("サンプルデータで試す", type="primary", use_container_width=True):
            set_products(load_sample_data(), "sample")
            navigate("商品一覧")
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("このアプリでできること")
        for number, title, body in [
            ("1", "商品を探す", "キーワード検索やカテゴリ絞り込みで、気になる商品を見つけます。"),
            ("2", "似た商品を見つける", "選んだ商品と特徴が近い商品をAIがスコアに基づいておすすめします。"),
            ("3", "傾向を分析する", "価格帯や評価、カテゴリ分布を可視化して分析できます。"),
        ]:
            st.markdown(
                f"""
                <div class="step">
                    <span class="step-num">{number}</span>
                    <strong>{title}</strong><br>
                    <span class="muted" style="margin-left:46px;">{body}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    st.subheader("主な機能")
    c1, c2, c3 = st.columns(3, gap="large")
    for col, title, body in [
        (c1, "商品検索・絞り込み", "キーワード検索やカテゴリ、価格帯、評価などで商品を簡単に検索できます。"),
        (c2, "類似商品おすすめ", "選択した商品と特徴が近い商品をAIがスコアに基づいておすすめします。"),
        (c3, "商品データ分析", "カテゴリ分布や価格帯、評価の傾向などをグラフで可視化して分析できます。"),
    ]:
        with col:
            st.markdown(f'<div class="feature-card"><h3>{title}</h3><p class="muted">{body}</p></div>', unsafe_allow_html=True)


def render_list() -> None:
    df = get_products()
    page_header("商品一覧", "豊富な商品から、あなたにぴったりのアイテムを見つけましょう。")
    filters, results = st.columns([0.32, 1], gap="large")
    with filters:
        st.subheader("キーワード検索")
        keyword = st.text_input("商品名・キーワード", placeholder="商品名・キーワードを入力")
        st.subheader("カテゴリ")
        categories = sorted(df["category"].unique().tolist())
        selected_categories = st.multiselect("カテゴリ", categories, default=categories)
        st.subheader("価格帯")
        min_price, max_price = int(df["price"].min()), int(df["price"].max())
        price_range = st.slider("価格", min_price, max_price, (min_price, max_price), step=500)
        st.subheader("評価")
        min_rating = st.slider("最低評価", 0.0, 5.0, 3.0, 0.1)
        sort_label = st.selectbox("並び替え", ["おすすめ順", "価格が安い順", "価格が高い順", "評価が高い順", "レビューが多い順"])

    filtered = df[
        df["category"].isin(selected_categories)
        & df["price"].between(price_range[0], price_range[1])
        & (df["rating"] >= min_rating)
    ].copy()
    if keyword:
        pattern = keyword.lower()
        filtered = filtered[
            filtered["name"].str.lower().str.contains(pattern, regex=False)
            | filtered["category"].str.lower().str.contains(pattern, regex=False)
            | filtered["description"].str.lower().str.contains(pattern, regex=False)
            | filtered["features"].str.lower().str.contains(pattern, regex=False)
        ]

    if sort_label == "価格が安い順":
        filtered = filtered.sort_values("price")
    elif sort_label == "価格が高い順":
        filtered = filtered.sort_values("price", ascending=False)
    elif sort_label == "評価が高い順":
        filtered = filtered.sort_values(["rating", "review_count"], ascending=False)
    elif sort_label == "レビューが多い順":
        filtered = filtered.sort_values("review_count", ascending=False)
    else:
        filtered = filtered.sort_values(["rating", "review_count"], ascending=False)

    with results:
        st.markdown(f"### 検索結果 `{len(filtered)}`件")
        if filtered.empty:
            st.info("条件に合う商品がありません。フィルターを変更してください。")
        for start in range(0, len(filtered), 2):
            cols = st.columns(2, gap="large")
            for col, (_, product) in zip(cols, filtered.iloc[start : start + 2].iterrows()):
                with col:
                    product_card(product)


def render_detail() -> None:
    df = get_products()
    product_id = st.session_state.selected_product_id or df.iloc[0]["product_id"]
    product = product_by_id(df, product_id)
    page_header("商品詳細", "商品の詳細情報とおすすめをご確認いただけます。")
    st.caption(f"ホーム / 商品一覧 / {product['name']}")

    image_col, info_col = st.columns([0.42, 0.58], gap="large")
    with image_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.image(product["image_url"], use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with info_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown(f'<span class="tag">{product["category"]}</span>', unsafe_allow_html=True)
        st.markdown(f"# {product['name']}")
        st.markdown(f'<div class="price">{yen(product["price"])} <span class="muted" style="font-size:14px;">税込</span></div>', unsafe_allow_html=True)
        st.markdown(
            f'<span class="stars">{stars(product["rating"])}</span> '
            f'{product["rating"]:.1f}（{int(product["review_count"])}件のレビュー）',
            unsafe_allow_html=True,
        )
        st.write(product["description"])
        st.divider()
        features = [feature.strip() for feature in product["features"].split(";") if feature.strip()]
        cols = st.columns(2)
        for index, feature in enumerate(features):
            cols[index % 2].markdown(f"✓ {feature}")
        b1, b2 = st.columns([1, 1])
        if b1.button("おすすめを見る", type="primary", use_container_width=True):
            navigate("おすすめ", product["product_id"])
            st.rerun()
        if b2.button("比較に追加", use_container_width=True):
            if product["product_id"] not in st.session_state.compare_ids:
                st.session_state.compare_ids.append(product["product_id"])
            navigate("比較")
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    desc_col, spec_col, rec_col = st.columns([0.28, 0.28, 0.44], gap="large")
    with desc_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("商品説明")
        st.write(product["description"])
        st.markdown("</div>", unsafe_allow_html=True)
    with spec_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("商品スペック")
        spec = pd.DataFrame(
            {
                "項目": ["カテゴリ", "価格", "評価", "レビュー数", "機能"],
                "内容": [product["category"], yen(product["price"]), f'{product["rating"]:.1f}', f'{int(product["review_count"])}件', product["features"].replace(";", " / ")],
            }
        )
        st.dataframe(spec, hide_index=True, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with rec_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("この商品に似たおすすめ")
        recs = similar_products(df, product["product_id"], 3)
        for _, rec in recs.iterrows():
            c1, c2 = st.columns([0.34, 0.66])
            c1.image(rec["image_url"], use_container_width=True)
            with c2:
                st.markdown(f"**{rec['name']}**")
                st.caption(f"{rec['category']} / {yen(rec['price'])} / 類似度 {rec['similarity']:.0%}")
                if st.button("詳細を見る", key=f"mini_{rec['product_id']}", use_container_width=True):
                    navigate("商品詳細", rec["product_id"])
                    st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)


def render_recommendations() -> None:
    df = get_products()
    product_id = st.session_state.selected_product_id or df.iloc[0]["product_id"]
    base = product_by_id(df, product_id)
    page_header("おすすめ結果", "選択した商品と特徴が近い商品を、類似度と理由付きで表示します。")
    st.markdown(f"### 選択中の商品: {base['name']}")
    recs = similar_products(df, product_id, 5)
    for _, rec in recs.iterrows():
        product_card(rec, show_reason=True)
        if st.button("この商品も比較する", key=f"compare_{rec['product_id']}", use_container_width=True):
            for item_id in [product_id, rec["product_id"]]:
                if item_id not in st.session_state.compare_ids:
                    st.session_state.compare_ids.append(item_id)
            navigate("比較")
            st.rerun()
        st.write("")


def render_compare() -> None:
    df = get_products()
    page_header("商品比較", "価格・評価・機能・レビュー数を並べて比較できます。")
    options = dict(zip(df["name"], df["product_id"]))
    current_names = df[df["product_id"].isin(st.session_state.compare_ids)]["name"].tolist()
    selected_names = st.multiselect("比較する商品", list(options.keys()), default=current_names)
    st.session_state.compare_ids = [options[name] for name in selected_names]

    selected = df[df["product_id"].isin(st.session_state.compare_ids)].copy()
    if selected.empty:
        st.info("比較する商品を選択してください。")
        return

    table = selected[["name", "category", "price", "rating", "review_count", "features"]].rename(
        columns={
            "name": "商品名",
            "category": "カテゴリ",
            "price": "価格",
            "rating": "評価",
            "review_count": "レビュー数",
            "features": "機能",
        }
    )
    table["価格"] = table["価格"].map(yen)
    st.markdown('<div class="comparison-table">', unsafe_allow_html=True)
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    cols = st.columns(min(3, len(selected)), gap="large")
    for col, (_, product) in zip(cols, selected.iterrows()):
        with col:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.image(product["image_url"], use_container_width=True)
            st.markdown(f"#### {product['name']}")
            st.metric("価格", yen(product["price"]))
            st.metric("評価", f'{product["rating"]:.1f}')
            st.metric("レビュー数", f'{int(product["review_count"])}件')
            st.markdown("</div>", unsafe_allow_html=True)


def render_analysis() -> None:
    df = get_products()
    page_header("商品分析", "クラスタリング結果、価格帯、評価、カテゴリ傾向を可視化します。")
    if len(df) < 3:
        st.info("分析には3件以上の商品データが必要です。")
        return

    preprocessor, matrix, _ = build_feature_model(df)
    cluster_count = st.slider("クラスタ数", 2, min(6, len(df) - 1), min(4, len(df) - 1))
    dense = matrix.toarray() if hasattr(matrix, "toarray") else matrix
    kmeans = KMeans(n_clusters=cluster_count, n_init=10, random_state=42)
    clusters = kmeans.fit_predict(dense)
    pca = PCA(n_components=2, random_state=42)
    points = pca.fit_transform(dense)
    score = silhouette_score(dense, clusters) if len(set(clusters)) > 1 else 0

    analysis_df = df.copy()
    analysis_df["cluster"] = clusters
    analysis_df["x"] = points[:, 0]
    analysis_df["y"] = points[:, 1]

    m1, m2, m3 = st.columns(3)
    m1.metric("商品数", f"{len(df)}件")
    m2.metric("クラスタ数", f"{cluster_count}")
    m3.metric("シルエットスコア", f"{score:.2f}")

    chart_df = analysis_df.rename(columns={"x": "PCA 1", "y": "PCA 2", "cluster": "クラスタ"})
    st.scatter_chart(chart_df, x="PCA 1", y="PCA 2", color="クラスタ", size="review_count", use_container_width=True)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("カテゴリ別の商品数")
        st.bar_chart(df["category"].value_counts())
    with c2:
        st.subheader("クラスタ別の平均値")
        summary = analysis_df.groupby("cluster")[["price", "rating", "review_count"]].mean().round(1)
        st.dataframe(summary.rename(columns={"price": "平均価格", "rating": "平均評価", "review_count": "平均レビュー数"}), use_container_width=True)

    st.subheader("クラスタごとの特徴")
    for cluster_id, group in analysis_df.groupby("cluster"):
        avg_price = group["price"].mean()
        avg_rating = group["rating"].mean()
        top_category = group["category"].mode().iloc[0]
        if avg_price >= df["price"].quantile(0.7):
            label = "高価格帯の商品"
        elif avg_rating >= df["rating"].quantile(0.7):
            label = "高評価の商品"
        elif group["review_count"].mean() >= df["review_count"].quantile(0.7):
            label = "人気商品の傾向"
        else:
            label = "コスパ重視の商品"
        st.markdown(
            f"**クラスタ {cluster_id}: {label}**  "
            f"主なカテゴリは `{top_category}`、平均価格は `{yen(avg_price)}`、平均評価は `{avg_rating:.1f}` です。"
        )


def render_sidebar() -> None:
    st.sidebar.title("RecoMart")
    st.sidebar.caption("商品データから、より納得できる商品選びへ")
    for page in ["トップ", "商品一覧", "商品詳細", "おすすめ", "比較", "分析"]:
        if st.sidebar.button(page, use_container_width=True):
            navigate(page)
            st.rerun()
    st.sidebar.divider()
    df = get_products()
    st.sidebar.metric("読み込み商品数", f"{len(df)}件")
    st.sidebar.caption(f"データ: {st.session_state.data_source}")


def main() -> None:
    inject_css()
    ensure_state()
    render_sidebar()
    page = st.session_state.page
    if page == "トップ":
        render_top()
    elif page == "商品一覧":
        render_list()
    elif page == "商品詳細":
        render_detail()
    elif page == "おすすめ":
        render_recommendations()
    elif page == "比較":
        render_compare()
    elif page == "分析":
        render_analysis()


if __name__ == "__main__":
    main()
