import gradio as gr

from velocv.ui.webapp import build_app

build_app().launch(theme=gr.themes.Ocean())
