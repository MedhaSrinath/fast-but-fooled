# app.py
"""Simple Streamlit app for the Fast But Fooled project.
Replace with your actual UI as needed.
"""
import streamlit as st
import pandas as pd
import numpy as np

st.title("Fast But Fooled Demo")

st.write("This is a placeholder Streamlit app. Use it as a starting point.")

# Example interactive component
num = st.slider("Select a number", 1, 100, 10)
st.write(f"You selected: {num}")

# Show a random dataframe
df = pd.DataFrame(np.random.randn(10, 3), columns=["A", "B", "C"])
st.line_chart(df)
