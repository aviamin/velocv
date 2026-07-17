import numpy as np
from velocv.tracking.classify import CATEGORY_DEFAULTS, ObjectCategory, classify_box


def test_known_category_gets_defaults():
    frame = np.zeros((480, 640, 3), np.uint8)
    cat = classify_box(frame, (100, 100, 50, 80),
                       predict_fn=lambda crop: ("sports ball", 0.9))
    assert cat.dim_type == "diameter"
    assert cat.default_size_m == 0.22
    assert cat.confidence == 0.9


def test_unknown_category_has_no_default_size():
    frame = np.zeros((480, 640, 3), np.uint8)
    cat = classify_box(frame, (0, 0, 50, 50),
                       predict_fn=lambda crop: ("frisbee", 0.7))
    assert cat.name == "frisbee" and cat.default_size_m is None
    assert cat.dim_type == "height"


def test_defaults_table_complete():
    for name, (dim, size) in CATEGORY_DEFAULTS.items():
        assert dim in ("diameter", "height") and size > 0
