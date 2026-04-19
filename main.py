import pandas as pd
import streamlit as st
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(page_title="Lagos House Price AI", page_icon="🏡", layout="wide")

# Custom CSS for a professional look
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button {
        background-color: #1a73e8;
        color: white;
        font-weight: bold;
        width: 100%;
        border-radius: 8px;
        height: 3em;
    }
    .price-display {
        background-color: #ffffff;
        padding: 30px;
        border-radius: 15px;
        border-left: 10px solid #1a73e8;
        box-shadow: 0 4px 10px rgba(0,0,0,0.1);
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 2. SIDEBAR (Project Credits & Cybersecurity Abstract) ---
with st.sidebar:
    st.title("Project Credits")
    st.markdown(f"""
    Developer: Fide-Nwaogu Chino Victoria  
    Reg. No: 20231367812  
    Dept: Cybersecurity (FUTO)
    
    ---
    Description: This application utilizes Predictive Analytics to estimate property values. 
    As a Cybersecurity project, it emphasizes Data Integrity through outlier filtering 
    and secure model inference.
    """)
    
    st.divider()
    show_stats = st.checkbox("Show Model Metrics", value=True)

# --- 3. DATA ENGINE ---
@st.cache_data
def load_and_clean():
    # Load your new dataset
    df = pd.read_csv('lagos_house_prices.csv')
    
    # Clean Price (Remove /year, symbols, and commas)
    df['Price_Clean'] = df['Price'].astype(str).str.replace('/year', '', case=False).str.replace(',', '').str.replace('₦', '')
    df['Price_Clean'] = pd.to_numeric(df['Price_Clean'], errors='coerce')
    
    # Extract numbers from strings like "4 beds"
    def extract_num(text):
        try: return float(str(text).split()[0])
        except: return 1.0
    
    for col in ['Bedrooms', 'Bathrooms', 'Toilets']:
        df[col] = df[col].apply(extract_num)
        
    # IQR Filtering: Removing extreme outliers to protect Model Integrity
    low, high = df["Price_Clean"].quantile([0.05, 0.95])
    df = df[(df["Price_Clean"] > low) & (df["Price_Clean"] < high)]
    
    return df.dropna(subset=['Price_Clean'])

df = load_and_clean()

# --- 4. MACHINE LEARNING MODEL ---
le = LabelEncoder()
df['City_Encoded'] = le.fit_transform(df['City'])

# Select Features for training
features = ['City_Encoded', 'Bedrooms', 'Bathrooms', 'Toilets', 'Serviced', 'Newly Built', 'Furnished']
X = df[features]
y = df['Price_Clean']

model = LinearRegression()
model.fit(X, y)
accuracy = r2_score(y, model.predict(X))

# --- 5. MAIN INTERFACE ---
st.title("🏡 Lagos Property Valuation System")
st.write("An Automated Machine Learning Solution for Real Estate Analysis")
st.divider()

col1, col2 = st.columns([1, 1.5])

with col1:
    st.subheader("Property Features")
    user_city = st.selectbox("City / Location", sorted(df['City'].unique()))
    user_bed = st.number_input("Number of Bedrooms", 1, 10, 3)
    user_bath = st.number_input("Number of Bathrooms", 1, 10, 2)
    user_toilet = st.number_input("Number of Toilets", 1, 10, 3)
    
    st.write("---")
    is_serviced = st.checkbox("Serviced Property")
    is_new = st.checkbox("Newly Built")
    is_furnished = st.checkbox("Fully Furnished")

with col2:
    st.subheader("Prediction Engine")
    
    if show_stats:
        st.info(f"📊 Model Accuracy (R²): {accuracy:.2%}")
        st.info(f"🗃️ Training Samples: {len(df):,} listings")

    if st.button("Generate Valuation Report"):
        # Prepare input for prediction
        input_data = pd.DataFrame({
            'City_Encoded': [le.transform([user_city])[0]],
'Bedrooms': [user_bed],
            'Bathrooms': [user_bath],
            'Toilets': [user_toilet],
            'Serviced': [int(is_serviced)],
            'Newly Built': [int(is_new)],
            'Furnished': [int(is_furnished)]
        })
        
        prediction = model.predict(input_data)[0]
        
        # Ensure price isn't unrealistically low for Lagos
        final_price = max(600000, prediction)
        
        st.markdown(f"""
            <div class="price-display">
                <p style="color: #5f6368; font-size: 1.2em; margin-bottom: 0;">ESTIMATED MARKET VALUE</p>
                <h1 style="color: #1a73e8; font-size: 3.5em; margin-top: 0;">₦{final_price:,.2f}</h1>
                <p style="font-weight: 500;">Based on real-time analysis in {user_city}</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.success("✅ Prediction generated successfully using Linear Regression.")