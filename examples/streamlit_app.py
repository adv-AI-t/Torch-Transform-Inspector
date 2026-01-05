"""
Streamlit entry point for the Torch Transform Inspector interactive UI.

Run this script to launch the interactive UI:
    streamlit run streamlit_app.py

Or from the package root:
    python -m streamlit run streamlit_app.py
"""

from transform_inspector.ui import render_streamlit_ui

if __name__ == "__main__":
    render_streamlit_ui()

