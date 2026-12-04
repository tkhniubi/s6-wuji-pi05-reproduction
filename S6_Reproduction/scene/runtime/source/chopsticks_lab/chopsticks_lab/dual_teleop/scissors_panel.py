"""Two identical aperture rectangles. No geometry or files change in UI callbacks."""
from ..dex_tasks.scissors_editor import validate_size


class ScissorsPanel:
    def __init__(self, requests, task):
        import omni.ui as ui
        self.requests = requests
        self.applied = list(task['dimensions']['grip_hole_mm'])
        self.drag = None
        self.allowed = False
        self.providers = []
        self.preview_size = None
        self.preview_buffer = None
        self.window = ui.Window('AST | Scissors', width=550, height=440, visible=False)
        with self.window.frame:
            with ui.VStack(spacing=8):
                ui.Label('两个指环同步 | 内孔尺寸 mm | 拖动蓝色右下角或修改 L / W', height=28)
                with ui.HStack(height=210, spacing=12):
                    for name in ('1', '2'):
                        with ui.VStack():
                            ui.Label(name, height=20, alignment=ui.Alignment.CENTER)
                            provider=ui.ByteImageProvider()
                            self.providers.append(provider)
                            ui.ImageWithProvider(provider, width=256, height=180,
                                fill_policy=ui.IwpFillPolicy.IWP_STRETCH,
                                mouse_pressed_fn=self._press,
                                mouse_released_fn=self._release,
                                mouse_hovered_fn=lambda inside:None if inside else self._release(),
                                mouse_moved_fn=self._move,
                                tooltip='拖动蓝色矩形调整两个内孔')
                with ui.HStack(height=28, spacing=6):
                    ui.Label('L', width=18)
                    self.length = ui.FloatDrag(min=60., max=100., step=.5)
                    ui.Label('W', width=18)
                    self.width = ui.FloatDrag(min=36., max=64., step=.5)
                    ui.Label('mm', width=30)
                self.length.model.set_value(self.applied[0]);self.width.model.set_value(self.applied[1])
                for field in (self.length, self.width):
                    field.model.add_value_changed_fn(lambda _:self.redraw())
                    field.model.add_begin_edit_fn(lambda _:setattr(requests, 'editing', True))
                    field.model.add_end_edit_fn(lambda _:setattr(requests, 'editing', False))
                with ui.HStack(height=30, spacing=6):
                    self.apply_button = ui.Button('APLY', clicked_fn=lambda:requests.request('ASZ'),
                        tooltip='应用尺寸并重置场景；必须 TP / REC OFF')
                    self.save_button = ui.Button('SAVE', clicked_fn=lambda:requests.request('ASV'),
                        tooltip='保存已应用的尺寸，后续启动使用；先 APLY')
                    ui.Button('DEF', clicked_fn=self.defaults, tooltip='预览恢复 80 x 48 mm；点击 APLY 才应用')
                self.size_label = ui.Label('', height=22)
                self.status = ui.Label('TP / REC OFF 后 APLY；试抓确认后 SAVE', height=40, word_wrap=True)
        self.redraw()

    def values(self):
        return validate_size(self.length.model.as_float, self.width.model.as_float)

    def preview_values(self):
        try:return self.values()
        except ValueError:return None

    def defaults(self):
        self.length.model.set_value(80.);self.width.model.set_value(48.)

    def show(self):
        self.window.visible = True

    def _press(self, x, y, button, *rest):
        if button == 0:
            self.drag = (x, y, *self.values())
            self.requests.editing = True

    def _move(self, x, y, *rest):
        if self.drag:
            sx, sy, length, width = self.drag
            length = max(60., min(100., length+(x-sx)/2.))
            width = max(36., min(64., length, width+(y-sy)/2.))
            self.length.model.set_value(round(length, 1))
            self.width.model.set_value(round(width, 1))

    def _release(self, *args):
        self.drag = None
        self.requests.editing = False

    def redraw(self):
        import omni.ui as ui
        try: length, width = self.values()
        except ValueError as exc:
            self.size_label.text = str(exc)
            self.apply_button.enabled = self.save_button.enabled = False
            return
        if self.preview_size != (length,width):
            import numpy as np
            # One shared, metric 2-D raster avoids Circle's circular aspect policy.
            yy,xx=np.mgrid[:180,:256]
            cx,cy=16+length,16+width
            outer=((xx-cx)/(length+16))**2+((yy-cy)/(width+16))**2 <= 1
            inner=((xx-cx)/length)**2+((yy-cy)/width)**2 < 1
            rgba=np.empty((180,256,4),dtype=np.uint8);rgba[:]=[65,65,65,255]
            rgba[outer & ~inner]=[21,27,32,255]
            x1,y1=round(16+length*2),round(16+width*2)
            rgba[15:17,16:x1+1]=rgba[y1-1:y1+1,16:x1+1]=[86,215,236,255]
            rgba[16:y1+1,15:17]=rgba[16:y1+1,x1-1:x1+1]=[86,215,236,255]
            rgba[y1-10:y1+2,x1-10:x1+2]=[86,215,236,255]
            self.preview_buffer=rgba
            for provider in self.providers:provider.set_data_array(rgba.reshape(-1),[256,180])
            self.preview_size=(length,width)
        dirty = any(abs(a-b) > .005 for a,b in zip((length,width),self.applied))
        self.size_label.text = f'L {length:g} x W {width:g} mm | BOTH | '+('DRAFT' if dirty else 'APPLIED')
        self.apply_button.enabled = self.allowed
        self.save_button.enabled = self.allowed and not dirty

    def refresh(self, allowed):
        self.allowed = bool(allowed)
        self.redraw()

    def applied_size(self, task, message):
        self.applied = list(task['dimensions']['grip_hole_mm'])
        self.status.text = message
        self.redraw()

    def close(self):
        self._release()
        self.window.visible = False
