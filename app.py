"""Hydrogen diffusion in Al-Mg-Zr: model explorer.

Run:  python -m streamlit run app.py
"""
import streamlit as st

import core
import visuals

st.set_page_config(page_title='H diffusion in Al-Mg-Zr', layout='wide', initial_sidebar_state='collapsed')
core.styles()
st.markdown(f'<style>{visuals.CSS}</style>', unsafe_allow_html=True)

pages = [st.Page('views/predictor.py', title='Predict D', default=True),
         st.Page('views/compare.py', title='Compare alloys', url_path='compare')]
nav = st.navigation(pages, position='hidden')

st.markdown(visuals.banner(), unsafe_allow_html=True)
links = st.columns([1, 1.2, 8])
for col, page in zip(links, pages):
    col.page_link(page)
nav.run()
