import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve

st.set_page_config(layout="wide")
st.title("🚀 PortKart Logistics Dashboard")

uploaded = st.file_uploader("Upload Dataset", type=["csv"])

if uploaded is None:
    st.warning("Upload dataset to continue")
    st.stop()

df = pd.read_csv(uploaded)

col1,col2,col3,col4 = st.columns(4)
col1.metric("Customers", len(df))
col2.metric("Avg Spend", int(df["monthly_spend_value"].mean()))
col3.metric("Avg Cost", int(df["total_cost"].mean()))
col4.metric("Conversion %", f"{df['will_choose_portkart'].mean()*100:.1f}%")

tab1,tab2,tab3 = st.tabs(["Overview","Segments","Model"])

with tab1:
    st.plotly_chart(px.histogram(df,x="industry",color="will_choose_portkart"),use_container_width=True)
    st.plotly_chart(px.scatter(df,x="distance_km",y="total_cost",color="will_choose_portkart"),use_container_width=True)

with tab2:
    X = pd.get_dummies(df.drop("will_choose_portkart",axis=1))
    kmeans = KMeans(n_clusters=3)
    df["cluster"] = kmeans.fit_predict(X)
    st.plotly_chart(px.scatter(df,x="monthly_spend_value",y="total_cost",color="cluster"),use_container_width=True)

with tab3:
    X = pd.get_dummies(df.drop("will_choose_portkart",axis=1))
    y = df["will_choose_portkart"]
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2)

    model = RandomForestClassifier()
    model.fit(X_train,y_train)
    preds = model.predict(X_test)

    st.write("Accuracy:", accuracy_score(y_test,preds))
    st.write("Precision:", precision_score(y_test,preds))
    st.write("Recall:", recall_score(y_test,preds))
    st.write("F1:", f1_score(y_test,preds))

    probs = model.predict_proba(X_test)[:,1]
    fpr,tpr,_ = roc_curve(y_test,probs)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr,y=tpr))
    st.plotly_chart(fig)
