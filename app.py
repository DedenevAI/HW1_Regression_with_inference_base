import base64
import pickle
from pathlib import Path
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
IMG_DIR = BASE_DIR / "img"


# стииииииииииииль
background = base64.b64encode((IMG_DIR / "gta6_bg.jpg").read_bytes()).decode()
st.markdown(
    f"""
    <style>
    .stApp {{
        background-image:
            linear-gradient(rgba(0, 0, 0, 0.65), rgba(0, 0, 0, 0.65)),
            url("data:image/jpeg;base64,{background}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    .stApp, .stApp * {{
        font-family: "Comic Sans MS", cursive !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# выгружаем модель и кодировщик из пикла
@st.cache_resource
def load_model():
    with open(BASE_DIR / "model.pickle", "rb") as file:
        return pickle.load(file)


artifacts = load_model()
encoder = artifacts["encoder"]
cat_cols = artifacts["cat_cols"]


# ввод характеристик
st.header("Характеристики авто")

with st.form("car_form"):
    year = st.number_input("Год выпуска", min_value=1900, value=2004)
    km_driven = st.number_input("Пробег", min_value=0, value=5000)
    mileage = st.number_input("Расход", min_value=0.0, value=12.0)
    engine = st.number_input("Объём двигателя", min_value=0.0, value=150.0)
    max_power = st.number_input("Мощность двигателя", min_value=0.0, value=100.0)

    fuel = st.selectbox("Тип топлива", encoder.categories_[cat_cols.index("fuel")])
    seller_type = st.selectbox("Тип продавца", encoder.categories_[cat_cols.index("seller_type")])
    transmission = st.selectbox("Коробка передач", encoder.categories_[cat_cols.index("transmission")])
    owner = st.selectbox("Количество предыдущих владельцев", encoder.categories_[cat_cols.index("owner")])
    seats = st.selectbox("Количество мест", encoder.categories_[cat_cols.index("seats")])

    submitted = st.form_submit_button("Предсказать")


# формируем датафрейм для предсказания
if submitted:
    car_df = pd.DataFrame([{
        "year": year,
        "km_driven": km_driven,
        "mileage": mileage,
        "engine": engine,
        "max_power": max_power,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
        "seats": seats,
    }])

    encoded = encoder.transform(car_df[cat_cols]) # используем обученный энкодер
    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(cat_cols),
        index=car_df.index,
    )
    X_new = pd.concat([car_df[artifacts["num_cols"]], encoded_df], axis=1)
    X_new = X_new[artifacts["feature_columns"]]

    predicted_price = artifacts["model"].predict(X_new)[0] #предиктим
    st.success(f"Предсказанная стоимость: {predicted_price:,.0f}")

st.header("Коэффициенты модельки")
coef_df = pd.DataFrame({
    "Признак": artifacts["feature_columns"],
    "Коэффициент": artifacts["model"].coef_,
}).sort_values("Коэффициент")
st.bar_chart(coef_df.set_index("Признак")["Коэффициент"])

# графики
st.header("EDA")
st.subheader("Матрица корреляций")
st.image(str(IMG_DIR / "eda_corr.png"))
st.subheader("Усиковая диаграмма стоимости авто по типу трансмиссии")
st.image(str(IMG_DIR / "eda_transmission.png"))
