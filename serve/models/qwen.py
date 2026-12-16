"""The Qwen dialect, every Qwen model's (the MoE Flash-Next and the dense hybrids): the model's Jinja chat template and
`<tool_call><function=...>` calls."""
from __future__ import annotations

from serve import frontend
from serve.models import Dialect
from serve.util.text import IM_END


class Qwen(Dialect):
    name = "qwen"
    stop_texts = (IM_END, "<|endoftext|>")
    reasoning_close = "\n</think>\n\n"
    effort_turn = "<|im_start|>system\n{}<|im_end|>\n"
    video_pad = "<|video_pad|>"
    video_marker = "<|vision_start|><|video_pad|><|vision_end|>"
    # chat_template.jinja: tools and several calls per turn, the efforts xhigh/medium/low, a leading system turn,
    # and `preserve_thinking`
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def __init__(self):
        self._accepts_high = True
        self._accepts_medium = True

    def effort_level(self, level):
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        if level == "max":
            return "xhigh"
        if level == "high":
            return "high" if self._accepts_high else "xhigh"
        if level == "medium":
            return "medium" if self._accepts_medium else "high" if self._accepts_high else "xhigh"
        return level

    def template(self, source):
        tpl = frontend.ChatTemplate(source)
        probe = [{"role": "user", "content": "x"}]
        for attr, level in (("_accepts_high", "high"), ("_accepts_medium", "medium")):
            try:
                tpl.render(probe, add_generation_prompt=True, reasoning_effort=level)
                setattr(self, attr, True)
            except Exception:
                setattr(self, attr, False)
        return tpl

    def parser(self, thinking, tools, stream_tools=True):
        return frontend.OutputParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def video_text(self, times, rows):
        # Qwen3-VL's processor at the model's release replaces the whole marker: per group "<t seconds>", then the
        # group's pads between its own start and end
        return "".join(f"<{t:.1f} seconds><|vision_start|>{self.video_pad * rows}<|vision_end|>" for t in times)

    def forced_opening(self, name):
        return frontend.CALL_START + (f"\n<function={name}>\n" if name else "\n<function=")
