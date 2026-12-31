"""On-canvas choice between an open segmentation and a new Step 1 batch."""

from aidas.ui.canvas_prompt import CanvasPrompt


class SegmentationSessionPrompt(CanvasPrompt):
    def __init__(self, parent, *, current, incoming, on_continue, on_load):
        super().__init__(
            parent, title="Previous Segmentation Session Detected",
            message="Continue this session or load the new crops?",
            details=f"Open now     {current}\nNew batch    {incoming}",
            warning="Loading new images discards unsaved changes.",
            cancel_text="Continue Previous Session", on_cancel=on_continue,
            confirm_text="Load New Images", on_confirm=on_load,
        )
        self.continue_btn = self.cancel_btn
        self.load_btn = self.confirm_btn
