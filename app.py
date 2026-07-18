import gradio as gr

from velocv.ui.webapp import _get_tracker, build_app

# Pre-load the SAM2 model before serving so the model-load cost (~7s) is
# paid once at startup instead of stalling the very first user's request.
_get_tracker()

build_app().launch(theme=gr.themes.Ocean())
