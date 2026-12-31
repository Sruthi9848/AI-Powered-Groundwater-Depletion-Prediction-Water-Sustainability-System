"""Run with: streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="AquaGuard AI", page_icon="💧", layout="wide")


def page(file: str, title: str, icon: str, default: bool = False):
    return st.Page(f"views/{file}.py", title=title, icon=icon, default=default)


st.navigation({
    "Start here": [page("farmer", "Check My Water", "💧", default=True)],
    "More details": [
        page("home", "Project Overview", "🏠"), page("explorer", "Data", "🔎"),
        page("prediction", "Prediction", "📈"), page("risk", "Risk", "⚠️"),
        page("explain", "Why this result?", "🧠"), page("nlp", "Read Reports", "📄"),
        page("assistant", "Ask Questions", "💬"), page("agents", "AI Agents", "🤖"),
        page("about", "Model Scores", "📊")],
}).run()
