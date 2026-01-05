"""
Example: How to launch the interactive Streamlit UI.

The UI is an optional feature that requires additional dependencies.
Install them with:
    pip install torch-transform-inspect[ui]

Then run:
    streamlit run streamlit_app.py

Or from the package root:
    python -m streamlit run streamlit_app.py

Alternatively, you can import and use the UI programmatically:
    from transform_inspector.ui import render_streamlit_ui
    render_streamlit_ui()
"""

# This is just a documentation file showing how to use the UI.
# The actual UI is launched via streamlit_app.py or by calling render_streamlit_ui()

if __name__ == "__main__":
    print(__doc__)

