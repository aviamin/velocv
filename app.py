import gradio as gr

from velocv.ui.webapp import _get_tracker, _get_yolo_predict, build_app

# Pre-load models before serving so their load cost is paid once at startup
# instead of stalling a user's request (SAM2 ~7s, YOLO smaller but same idea).
_get_tracker()
_get_yolo_predict()

build_app().launch(theme=gr.themes.Ocean(), server_name="0.0.0.0")
