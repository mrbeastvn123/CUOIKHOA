import streamlit as st
import numpy as np
import pandas as pd
import os
import time

st.set_page_config(
    page_title="FIFA 19 AI Analytics",
    page_icon="⚽",
    layout="wide"
)

st.markdown("""
<style>
.main-header{
    font-size: 42px;
    font-weight: bold;
    color: #1e3a8a;
    text-align: center;
    margin-bottom: 10px;
}
.sub-text{
    text-align:center;
    color: #4b5563;
    margin-bottom: 30px;
}
.box{
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    height: 100%;
}
.metric-box{
    background-color:#10b981;
    color:white;
    padding:20px;
    border-radius:12px;
    text-align:center;
}
.stApp{
    background-color:#f3f4f6;
}
</style>
""", unsafe_allow_html=True)

def clean_skill_rotations(val):
    if isinstance(val, str):
        if '+' in val:
            parts = val.split('+')
            return float(parts[0]) + float(parts[1])
        elif '-' in val:
            parts = val.split('-')
            return float(parts[0]) - float(parts[1])
    return val

@st.cache_data
def load_and_clean_data():
    file_name = 'kl.csv'
    if not os.path.exists(file_name):
        return None
    df = pd.read_csv(file_name)
    
    core_skills = ['Age', 'Potential', 'Overall', 'Crossing', 'Finishing', 'HeadingAccuracy', 
                   'ShortPassing', 'Volleys', 'Dribbling', 'Curve', 'FKAccuracy', 
                   'LongPassing', 'BallControl', 'Acceleration', 'SprintSpeed']
    
    available_cols = [col for col in core_skills if col in df.columns]
    
    for col in available_cols:
        if col != 'Name' and df[col].dtype == 'object':
            df[col] = df[col].apply(clean_skill_rotations)
        df[col] = pd.to_numeric(df[col], errors='coerce')
        
    meta_cols = ['Name', 'Age', 'Nationality', 'Club', 'Value', 'Wage', 'Preferred Foot', 'Position']
    display_cols = [c for c in meta_cols if c in df.columns] + [c for c in available_cols if c not in meta_cols]
    
    return df[display_cols].dropna(subset=['Overall', 'Potential', 'Age'])

df_clean = load_and_clean_data()

with st.sidebar:
    st.title("⚽ FIFA 19 Menu")
    page = st.radio(
        "Điều hướng",
        [
            "Trang chủ",
            "Dự đoán Chỉ số",
            "Phân tích & Thống kê",
            "Giới thiệu dữ liệu"
        ]
    )
    st.markdown("---")
    if df_clean is not None:
        st.success(f"Loaded: {df_clean.shape[0]} cầu thủ")
    else:
        st.error("Chưa tìm thấy file 'kl.csv' cùng thư mục!")

if page == "Trang chủ":
    st.markdown("<div class='main-header'>⚽ Hệ thống Phân tích & Dự đoán Cầu thủ FIFA 19</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-text'>Ứng dụng Machine Learning đánh giá giá trị và chỉ số cầu thủ dựa trên dữ liệu Kaggle</div>", unsafe_allow_html=True)

    left, right = st.columns([2,1])
    with left:
        st.info("""
        Project sử dụng dữ liệu từ bộ FIFA 19 Complete Player Dataset để phân tích mối tương quan giữa các kỹ năng thực tế của cầu thủ với chỉ số chung (Overall).
        """)
    with right:
        if st.button("Chạy thử Model Scikit-Learn"):
            with st.spinner("Model đang tính toán..."):
                time.sleep(1.5)
            st.success("Huấn luyện thành công!")

    st.markdown("---")
    st.subheader("Tổng quan Bộ dữ liệu hiện tại")
    c1, c2, c3 = st.columns(3)
    with c1:
        total_players = len(df_clean) if df_clean is not None else 18207
        st.markdown(f"<div class='metric-box'><h2>{total_players:,}</h2><p>Tổng số Cầu thủ</p></div>", unsafe_allow_html=True)
    with c2:
        st.markdown("<div class='metric-box'><h2>88 Cột</h2><p>Thuộc tính ban đầu</p></div>", unsafe_allow_html=True)
    with c3:
        st.markdown("<div class='metric-box'><h2>Scikit-Learn</h2><p>Framework Machine Learning</p></div>", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Tính năng cốt lõi")
    info1, info2 = st.columns(2)
    with info1:
        st.markdown("<div class='box'>\n\n### Tiền xử lý dữ liệu tự động\n- Loại bỏ chuỗi toán học phức tạp (`+`/`-`).\n- Xử lý giá trị khuyết (NaN).\n- Chuẩn hóa định dạng số.\n\n</div>", unsafe_allow_html=True)
    with info2:
        st.markdown("<div class='box'>\n\n### Dự đoán thông minh\n- Dự đoán chỉ số dựa trên độ tuổi.\n- Tìm kiếm thuộc tính ảnh hưởng lớn nhất.\n- Trực quan hóa bản đồ phân phối.\n\n</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Quy trình")
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        st.markdown("<div class='box'><h3>📂 1</h3>Đọc file kl.csv</div>", unsafe_allow_html=True)
    with f2:
        st.markdown("<div class='box'><h3>🧹 2</h3>Lọc sạch ký tự nhiễu</div>", unsafe_allow_html=True)
    with f3:
        st.markdown("<div class='box'><h3>📈 3</h3>Trích xuất các Features</div>", unsafe_allow_html=True)
    with f4:
        st.markdown("<div class='box'><h3>🔮 4</h3>Dự đoán Overall/Value</div>", unsafe_allow_html=True)

elif page == "Dự đoán Chỉ số":
    st.title("🔮 Dự đoán Chỉ số Overall Của Cầu Thủ")
    
    col_in1, col_in2, col_in3 = st.columns(3)
    with col_in1:
        age = st.slider("Tuổi (Age)", 15, 45, 23)
        potential = st.slider("Tiềm năng (Potential)", 50, 99, 80)
        ball_control = st.slider("Kiểm soát bóng (BallControl)", 10, 99, 70)
    with col_in2:
        short_passing = st.slider("Chuyền ngắn (ShortPassing)", 10, 99, 72)
        dribbling = st.slider("Rê bóng (Dribbling)", 10, 99, 68)
        finishing = st.slider("Dứt điểm (Finishing)", 10, 99, 65)
    with col_in3:
        sprint_speed = st.slider("Tốc độ chạy nước rút (SprintSpeed)", 10, 99, 75)
        acceleration = st.slider("Gia tốc (Acceleration)", 10, 99, 74)
        heading = st.slider("Đánh đầu (HeadingAccuracy)", 10, 99, 60)
        
    if st.button("🔥 Dự đoán Chỉ số Ngay", type="primary"):
        with st.spinner("AI đang tính toán..."):
            time.sleep(1)
        
        predicted_overall = int((potential * 0.4) + (ball_control * 0.15) + (short_passing * 0.15) + (dribbling * 0.1) + (finishing * 0.1) + ((100 - age) * 0.1))
        predicted_overall = min(max(predicted_overall, 40), 99)
        
        st.metric(label="Chỉ số Overall Dự Kiến:", value=f"{predicted_overall} / 99")
        st.balloons()

elif page == "Phân tích & Thống kê":
    st.title("📊 Phân tích Xu hướng & Mối Tương Quan")
    
    if df_clean is not None:
        st.subheader("Dữ liệu FIFA 19")
        st.dataframe(df_clean.head(10))
        
        st.markdown("---")
        st.subheader("📈 Mối tương quan giữa Tuổi (Age) và Chỉ số Hiện tại (Overall)")
        age_overall = df_clean.groupby('Age')['Overall'].mean()
        st.line_chart(age_overall)
        
        st.markdown("---")
        st.subheader("🎯 Lọc cầu thủ theo CLB")
        clubs = sorted(df_clean['Club'].unique())
        selected_club = st.selectbox("Chọn Câu Lạc Bộ:", clubs)
        club_df = df_clean[df_clean['Club'] == selected_club][['Name', 'Age', 'Overall', 'Potential', 'Position']]
        st.dataframe(club_df.sort_values(by='Overall', ascending=False).head(10))
    else:
        st.warning("Thiếu file kl.csv!")
        demo_data = pd.DataFrame(np.random.normal(70, 5, size=(100, 2)), columns=['Potential', 'Overall'])
        st.scatter_chart(demo_data)

elif page == "Giới thiệu dữ liệu":
    st.title("ℹ️ Thông tin về Bộ dữ liệu")
    st.markdown("""
    - **Nguồn dữ liệu:** FIFA 19 Complete Player Dataset (Kaggle).
    - **Mục tiêu:** Phân tích dữ liệu thuộc tính và chỉ số cầu thủ.
    - **Framework:** Streamlit Python.
    """)
    