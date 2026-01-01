import streamlit as st
import requests

BASE_URL = "http://127.0.0.1:8000/api/ask"

st.title("🤖 AI Codebase Assistant")

query = st.text_input("Ask something about your code")

if st.button("Ask"):
    res = requests.post(BASE_URL, json={"question": query})
    if res.status_code == 200:
        st.subheader("AI Answer")
        st.write(res["answer"])

        st.subheader("Relevant Code")
        for obj in res["context"]:
            st.code(obj["code"], language=obj["language"] or "python")
    else:
        st.write("404 error")

