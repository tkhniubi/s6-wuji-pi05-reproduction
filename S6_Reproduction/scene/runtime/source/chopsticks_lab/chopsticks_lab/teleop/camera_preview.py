"""RGB array GUI preview: reuses sensor images, creates no extra render product."""
from __future__ import annotations

import time


class RGBCameraPreview:
    UPLOAD_API = "ByteImageProvider.set_data_array_numpy_uint8"

    def __init__(self, *, restore_main_view):
        import omni.ui as ui
        self.window = ui.Window("D405 wrist + D455 head | virtual RGB", width=885, height=315,
            position_x=20, position_y=320, flags=ui.WINDOW_FLAGS_NO_FOCUS_ON_APPEARING | ui.WINDOW_FLAGS_NO_SAVED_SETTINGS)
        self.providers, self.buffers = {}, {}
        with self.window.frame:
            with ui.VStack(spacing=4):
                with ui.HStack(height=24):
                    self.status = ui.Label("Waiting for a fresh simulated RGB pair")
                    ui.Button("Restore main view", width=145, clicked_fn=restore_main_view)
                with ui.HStack(spacing=8):
                    for model in ("D405", "D455"):
                        with ui.VStack():
                            ui.Label(model + " | ideal RGB | mount uncalibrated", height=24)
                            self.providers[model] = ui.ByteImageProvider()
                            ui.ImageWithProvider(self.providers[model], width=424, height=240)

    def update(self, sample, cache):
        import numpy as np
        started = time.monotonic()
        for model, provider in self.providers.items():
            rgb = sample["frames"][model]
            h, w = rgb.shape[:2]
            rgba = self.buffers.get(model)
            if rgba is None or rgba.shape != (h, w, 4):
                rgba = np.empty((h, w, 4), dtype=np.uint8)
                rgba[..., 3] = 255
                self.buffers[model] = rgba
            rgba[..., :3] = rgb
            # omni.ui 2.27.1 exposes a typed ndarray overload. Passing memoryview
            # to generic set_bytes_data walks a Python sequence (~27 ms/pair in
            # the measured 640x360 GUI run); pass contiguous uint8 storage directly.
            provider.set_data_array(rgba.reshape(-1), [w, h])
        rate = ((cache.count-1)/(cache.last_wall-cache.first_wall)) if cache.count > 1 else None
        rate_text = f"{rate:.1f} pairs/wall s" if rate is not None else "measuring..."
        self.status.text = f"RGB only | {rate_text} | no media recording"
        cache.add_cost("preview_upload", time.monotonic()-started)

    def close(self):
        self.window.destroy()
