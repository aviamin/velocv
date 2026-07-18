"""SAM2 video tracking behind the Tracker interface (transformers backend).

API verified against transformers==5.14.1 (Sam2VideoModel / Sam2VideoProcessor /
Sam2VideoInferenceSession) by introspecting the installed package and
cross-checking huggingface's `sam2_video.md` doc via Context7 (see
task-10-report.md for the full trail). One thing worth calling out because it
differs from the plan's original sketch: `propagate_in_video_iterator` takes a
native `reverse: bool` argument and, when `start_frame_idx` is left as `None`,
defaults to the earliest frame that has conditioning input (i.e. the prompt
frame). That means backward propagation from a non-zero prompt frame does NOT
require building a second inference session over a manually-reversed frame
list -- a single session handles both directions by calling
`propagate_in_video_iterator` twice (once forward, once with `reverse=True`).
This is both simpler and cheaper (the video is only encoded once) than the
two-session approach in the original sketch.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch


class Sam2Tracker:
    """Wraps Meta's SAM2 video model (via transformers) behind the `Tracker`
    protocol: `track(frames, box, prompt_frame_idx) -> list[np.ndarray]`.
    """

    def __init__(self, model_id: str = "facebook/sam2.1-hiera-tiny",
                 device: str = "cpu"):
        from transformers import Sam2VideoModel, Sam2VideoProcessor
        self.device = device
        self.model = Sam2VideoModel.from_pretrained(model_id).to(device).eval()
        self.processor = Sam2VideoProcessor.from_pretrained(model_id)

    def track(self, frames: list[np.ndarray], box: tuple[int, int, int, int],
              prompt_frame_idx: int,
              on_frame: Callable[[int, int], None] | None = None
              ) -> list[np.ndarray]:
        """One boolean mask (H, W) per frame; empty mask means lost.

        `frames` arrive as BGR uint8 (OpenCV/cv2.VideoCapture convention) and
        are converted to RGB before being handed to the model. `box` is
        `(x, y, w, h)` in pixel coordinates on `frames[prompt_frame_idx]`.
        `on_frame(done, total)`, if given, is called after each frame's mask
        is computed (SAM2-tiny is CPU-bound at roughly 2s/frame regardless of
        input resolution -- the model always resizes to a fixed 1024x1024
        internally -- so per-frame progress is the only lever a caller has
        for showing the user this isn't stuck).
        """
        n = len(frames)
        if n == 0:
            return []
        h, w = frames[0].shape[:2]

        rgb = [f[:, :, ::-1].copy() for f in frames]  # BGR -> RGB, one array per frame

        session = self.processor.init_video_session(
            video=rgb, inference_device=self.device)

        bx, by, bw, bh = box
        self.processor.add_inputs_to_inference_session(
            inference_session=session,
            frame_idx=prompt_frame_idx,
            obj_ids=1,
            input_boxes=[[[bx, by, bx + bw, by + bh]]],
        )

        masks: dict[int, np.ndarray] = {}
        with torch.inference_mode():
            # Forward pass: prompt_frame_idx -> last frame. `start_frame_idx`
            # is passed explicitly rather than relying on auto-detection --
            # the iterator's auto-detect path looks at
            # `output_dict_per_obj[...]["cond_frame_outputs"]`, which is only
            # populated once a frame has actually been run through the model,
            # not merely after `add_inputs_to_inference_session`.
            for out in self.model.propagate_in_video_iterator(
                    session, start_frame_idx=prompt_frame_idx):
                masks[out.frame_idx] = self._to_bool_mask(out.pred_masks, h, w)
                if on_frame is not None:
                    on_frame(len(masks), n)

            # Backward pass: prompt_frame_idx -> 0. Native `reverse=True`
            # reuses the SAME session (video already encoded once); when
            # prompt_frame_idx == 0 the iterator naturally yields nothing.
            if prompt_frame_idx > 0:
                for out in self.model.propagate_in_video_iterator(
                        session, start_frame_idx=prompt_frame_idx, reverse=True):
                    masks[out.frame_idx] = self._to_bool_mask(out.pred_masks, h, w)
                    if on_frame is not None:
                        on_frame(len(masks), n)

        empty = np.zeros((h, w), dtype=bool)
        return [masks.get(i, empty) for i in range(n)]

    def _to_bool_mask(self, pred_masks, h: int, w: int) -> np.ndarray:
        processed = self.processor.post_process_masks(
            [pred_masks], original_sizes=[[h, w]], binarize=True)[0]
        if torch.is_tensor(processed):
            processed = processed.detach().cpu().numpy()
        return np.asarray(processed).squeeze() > 0
