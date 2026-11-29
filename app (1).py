import altair as alt
import pandas as pd
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

st.set_page_config(page_title="Flower Classifier", page_icon="🌸", layout="wide")


@st.cache_data
def load_data():
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "target"]
    names = dict(enumerate(iris.target_names))
    df["species"] = df["target"].map(names)
    return df, list(iris.target_names)


df, class_names = load_data()
features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

MODELS = {
    "Random Forest": lambda: RandomForestClassifier(n_estimators=200, random_state=42),
    "K-Nearest Neighbors": lambda: KNeighborsClassifier(n_neighbors=5),
    "Logistic Regression": lambda: LogisticRegression(max_iter=500),
}


@st.cache_resource
def train(model_name: str, test_size: float):
    X_train, X_test, y_train, y_test = train_test_split(
        df[features], df["target"], test_size=test_size, random_state=42, stratify=df["target"]
    )
    model = MODELS[model_name]()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return model, accuracy_score(y_test, preds), confusion_matrix(y_test, preds)


st.title("🌸 Flower Classifier")
st.caption("Aplikasi Data Science: eksplorasi data dan prediksi spesies bunga Iris.")
st.markdown("**Nama:** Petra G R D Lena &nbsp;|&nbsp; **NIM:** 22220039")

tab_predict, tab_eda, tab_model = st.tabs(["🔮 Prediksi", "📊 Eksplorasi Data", "🧠 Evaluasi Model"])

with st.sidebar:
    st.markdown("**Petra G R D Lena**  \nNIM: 22220039")
    st.divider()
    st.header("Pengaturan Model")
    model_name = st.selectbox("Algoritma", list(MODELS.keys()))
    test_size = st.slider("Ukuran data uji", 0.1, 0.5, 0.2, 0.05)

model, acc, cm = train(model_name, test_size)

with tab_predict:
    st.subheader("Masukkan ukuran bunga (cm)")
    c1, c2 = st.columns(2)
    with c1:
        sl = st.slider("Sepal length", 4.0, 8.0, 5.8, 0.1)
        sw = st.slider("Sepal width", 2.0, 4.5, 3.0, 0.1)
    with c2:
        pl = st.slider("Petal length", 1.0, 7.0, 4.3, 0.1)
        pw = st.slider("Petal width", 0.1, 2.5, 1.3, 0.1)

    sample = pd.DataFrame([[sl, sw, pl, pw]], columns=features)
    pred = model.predict(sample)[0]
    proba = model.predict_proba(sample)[0]

    st.success(f"Prediksi spesies: **{class_names[pred].capitalize()}**")
    proba_df = pd.DataFrame({"species": class_names, "probabilitas": proba})
    st.altair_chart(
        alt.Chart(proba_df)
        .mark_bar()
        .encode(x="species:N", y=alt.Y("probabilitas:Q", scale=alt.Scale(domain=[0, 1])), color="species:N")
        .properties(height=300),
        use_container_width=True,
    )

with tab_eda:
    st.subheader("Dataset")
    st.dataframe(df.drop(columns="target"), use_container_width=True, height=250)
    st.write(df[features].describe())

    x = st.selectbox("Sumbu X", features, index=2)
    y = st.selectbox("Sumbu Y", features, index=3)
    st.altair_chart(
        alt.Chart(df)
        .mark_circle(size=70)
        .encode(x=x, y=y, color="species:N", tooltip=features + ["species"])
        .interactive()
        .properties(height=400),
        use_container_width=True,
    )

    feat = st.selectbox("Distribusi fitur", features)
    st.altair_chart(
        alt.Chart(df)
        .mark_bar(opacity=0.7)
        .encode(alt.X(feat, bin=alt.Bin(maxbins=20)), y="count()", color="species:N")
        .properties(height=300),
        use_container_width=True,
    )

with tab_model:
    st.subheader(f"{model_name}")
    st.metric("Akurasi pada data uji", f"{acc:.2%}")
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    st.write("Confusion matrix (baris = aktual, kolom = prediksi)")
    st.dataframe(cm_df)
    if hasattr(model, "feature_importances_"):
        imp = pd.DataFrame({"fitur": features, "importance": model.feature_importances_})
        st.altair_chart(
            alt.Chart(imp).mark_bar().encode(x="importance:Q", y=alt.Y("fitur:N", sort="-x")),
            use_container_width=True,
        )
