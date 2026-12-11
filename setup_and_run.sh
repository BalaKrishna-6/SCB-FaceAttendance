#!/bin/bash
cd "$(dirname "$0")"
pip uninstall -y opencv-python opencv-contrib-python opencv-python-headless opencv-contrib-python-headless
pip install --quiet streamlit plotly pandas pillow openpyxl scikit-learn "opencv-contrib-python-headless<5"
python3 -m streamlit run app_streamlit.py --server.port 8080
