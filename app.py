import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Insurance Predictor Pro", page_icon="💊", layout="wide")

st.markdown("""
<style>
.stApp {
       background-color: #000000;
   }
.main-header {
       font-size: 3.5rem;
       color: #ffffff;
       text-align: center;
       font-weight: bold;
   }
.stButton>button {
       background: linear-gradient(90deg, #3b82f6 0%, #8b5cf6 100%);
       color: white;
       font-size: 22px;
       border-radius: 12px;
       border: none;
       padding: 10px 20px;
   }
  h1, h2, h3, h4, p, label {
       color: #ffffff!important;
   }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">🏥 MediSure AI: Premium & Claim Estimator</p>', unsafe_allow_html=True)
st.markdown("### <center style='color:#bfdbfe;'>AI-Powered | Premium + Cleam Forecast</center>", unsafe_allow_html=True)

st.markdown("---")

try:
    df = pd.read_csv("insurance.csv")
except:
    st.error("❌ insurance.csv file nahi mili!")
    st.stop()

df_orig = df.copy()
df['sex'] = df['sex'].map({'male': 1, 'female': 0})
df['smoker'] = df['smoker'].map({'yes': 1, 'no': 0})
df['region'] = df['region'].map({'northeast': 0, 'northwest': 1, 'southeast': 2, 'southwest': 3})

X = df.drop('charges', axis=1)
y = df['charges']
rf_model = RandomForestRegressor(random_state=42).fit(X, y)

col1, col2, col3 = st.columns([1.2, 1, 1])

with col1:
    st.markdown("#### 📝 **Enter Your Details**")
    age = st.slider("🎂 Age", 18, 100, 25)
    bmi = st.slider("⚖️ BMI", 15.0, 50.0, 22.0, 0.1)
    children = st.number_input("👶 Children", 0, 5, 0)
    sex = st.selectbox("⚧️ Gender", ["male", "female"])
    smoker = st.selectbox("🚬 Smoker?", ["no", "yes"])
    region = st.selectbox("📍 Region", ["northeast", "northwest", "southeast", "southwest"])

    if st.button("🔮 PREDICT NOW", type="primary", use_container_width=True):
        sex_num = 1 if sex == "male" else 0
        smoker_num = 1 if smoker == "yes" else 0
        region_map = {"northeast": 0, "northwest": 1, "southeast": 2, "southwest": 3}
        region_num = region_map[region]

        input_data = [[age, sex_num, bmi, children, smoker_num, region_num]]
        prediction = rf_model.predict(input_data)

        # INDIA KE HISAB SE ADJUST
        usd_cost = prediction[0] / 10
        inr_yearly = usd_cost * 96.27
        inr_monthly = inr_yearly / 12

        # CLAIM AMOUNT CALCULATION - Naya Feature
        if smoker == "yes":
            claim_percent = 0.60 # 60% for smokers
        elif age > 60:
            claim_percent = 0.75 # 75% for senior citizens
        else:
            claim_percent = 0.85 # 85% for healthy non-smokers

        claim_amount = inr_yearly * claim_percent

        st.markdown("### 💰 **Premium Details**")
        st.markdown(f"**Yearly Premium**: ₹{inr_yearly:,.0f}")
        st.markdown(f"**Monthly Premium**: ₹{inr_monthly:,.0f}")

        st.markdown("### 🏥 **Claim Estimation**")
        st.markdown(f"**Expected Claim**: ₹{claim_amount:,.0f}")
        st.markdown(f"**Coverage**: {claim_percent*100:.0f}% of premium")

        if smoker == "yes":
            st.error("⚠️ **Alert**: Smoking reduces claim coverage to 60%")
        elif age > 60:
            st.warning("⚠️ **Note**: Senior citizen - 75% coverage")
        else:
            st.success("✅ **Great**: You get 85% claim coverage!")

with col2:
    fig1 = px.box(df_orig, x='smoker', y='charges', color='smoker',
                  title='🚬 Smoking Impact on Premium',
                  color_discrete_map={'yes':'#ef4444', 'no':'#3b82f6'})
    fig1.update_layout(plot_bgcolor='#000000', paper_bgcolor='#000000', font_color='#ffffff',
                       yaxis_title="Charges (USD/year)")
    st.plotly_chart(fig1, use_container_width=True)

with col3:
    fig3 = px.scatter(df_orig, x='age', y='charges', color='charges',
                      title='🎂 Age vs Premium Trend',
                      color_continuous_scale='Blues')
    fig3.update_layout(plot_bgcolor='#000000', paper_bgcolor='#000000', font_color='#ffffff',
                       yaxis_title="Charges (USD/year)")
    st.plotly_chart(fig3, use_container_width=True)

st.markdown("---")

col4, col5 = st.columns(2)

with col4:
    fig4 = px.scatter(df_orig, x='bmi', y='charges', color='sex',
                      title='⚖️ BMI vs Premium',
                      color_discrete_map={'male':'#3b82f6', 'female':'#8b5cf6'})
    fig4.update_layout(plot_bgcolor='#000000', paper_bgcolor='#000000', font_color='#ffffff',
                       yaxis_title="Charges (USD/year)")
    st.plotly_chart(fig4, use_container_width=True)

with col5:
    st.markdown("### 📊 **Claim Rules**")
    st.info("🚬 **Smoker**: 60% coverage")
    st.info("👴 **Age > 60**: 75% coverage")
    st.info("✅ **Healthy Adult**: 85% coverage")
    st.warning("⚠️ **Note**: Ye approximation hai real claim company policy pe depend karta hai")

st.markdown("---")
st.subheader("🎯 **Which Factor Matters Most for Premium?**")
importance = rf_model.feature_importances_
features = ['Age', 'Gender', 'BMI', 'Children', 'Smoker', 'Region']
colors = ['#ef4444', '#f97316', '#eab308', '#22c55e', '#3b82f6', '#8b5cf6']
fig6 = go.Figure(data=[go.Bar(x=features, y=importance, marker_color=colors)])
fig6.update_layout(title='Feature Importance - Model Analysis',
                   plot_bgcolor='#000000',
                   paper_bgcolor='#000000',
                   font_color='#ffffff')
st.plotly_chart(fig6, use_container_width=True)