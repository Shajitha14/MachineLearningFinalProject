#import necessary libraries
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from kneed import KneeLocator
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler


#page setup
st.set_page_config(page_icon="👥",page_title="CUSTOMER SEGMENTATION",layout="wide")

#load the data
st.subheader('UPLOAD DATA')
st.write('(required column- Annual Income (k$), Spending Score (1-100)')
file = st.file_uploader(" ",type=["csv"])
df = None
if file:
    df = pd.read_csv(file)


with st.sidebar:
    st.title("CUSTOMER SEGMENTATION")
    st.image('https://cdn-icons-png.flaticon.com/512/7111/7111143.png')
    if df is not None:
        features = st.multiselect("Select Features: ",options=df.columns, default=["Annual Income (k$)","Spending Score (1-100)"]) #static for these column names only
        df = df.loc[:,features]

def preprocessing(df):
    #encoding
    encoder = LabelEncoder()
    for col in df.columns:
        if df[col].dtype==object:
            df[col] = encoder.fit_transform(df[col])

def elbow():
    out = []
    k_values = range(1,11)

    for i in k_values:
        model = KMeans(n_clusters=i)
        model.fit(df)
        out.append(model.inertia_)

    KL = KneeLocator(k_values,out,curve="convex",direction="decreasing")
    df1 = pd.DataFrame({"K_val":k_values,"inertia":out})

    st.subheader("ELBOW CURVE")
    fig = st.line_chart(data=df1,x="K_val",y="inertia")

    return KL.elbow

if df is not None:
    st.subheader("Samples of the data uploaded for visualization and clustering-")
    st.write(df.sample(10))

    preprocessing(df) 

    #optimized K value
    K = elbow()

    #model training
    model = KMeans(n_clusters=K)
    model.fit(df)
    labels = model.labels_
    df["clusters"] = labels

   
def preprocessing(df):
    df = df.copy()
    encoder = LabelEncoder()
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = encoder.fit_transform(df[col])

    scaler = StandardScaler()
    df_scaled = scaler.fit_transform(df)
    return df, df_scaled

def elbow(data):
    out = []
    k_values = range(1,11)

    for i in k_values:
        model = KMeans(n_clusters=i, random_state=42)
        model.fit(data)
        out.append(model.inertia_)

    KL = KneeLocator(k_values, out, curve="convex", direction="decreasing")

    st.line_chart(pd.DataFrame({"K": k_values, "Inertia": out}).set_index("K"))

    return KL.elbow if KL.elbow else 3
def preprocessing(df):
    df = df.copy()
    encoder = LabelEncoder()
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = encoder.fit_transform(df[col])

    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    df_scaled = scaler.fit_transform(df)

    return df, df_scaled
df, df_scaled = preprocessing(df)

model = KMeans(n_clusters=K, random_state=42)
model.fit(df_scaled)

labels = model.labels_

score = silhouette_score(df_scaled, labels)
st.write(f"Silhouette Score: {score:.3f}")

score = silhouette_score(df_scaled, labels)
st.write(f"Silhouette Score: {score:.3f}")

user_k = st.sidebar.slider("Select number of clusters", 2, 10, K)
model = KMeans(n_clusters=user_k, random_state=42)
x_axis = st.selectbox("X-axis", df.columns)
y_axis = st.selectbox("Y-axis", df.columns)
st.subheader("Cluster Summary")
st.write(df.groupby("clusters").mean())

st.scatter_chart(df, x=x_axis, y=y_axis, color="clusters")
    #visualization
st.subheader("CLUSTERED DATA")
st.scatter_chart(data=df,x="Annual Income (k$)",y="Spending Score (1-100)",color="clusters")