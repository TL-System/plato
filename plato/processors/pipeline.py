"""Run the steps of a payload transfer in order."""

from typing import Any

from plato.processors import base, safetensor_decode, safetensor_encode


class Processor(base.Processor):
    """A sequence of processors that callbacks can adjust before each transfer."""

    def __init__(self, processors: list[base.Processor], *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.processors = processors

    def set_at_codec(
        self, *steps: base.Processor, remove: tuple[str, ...] = ()
    ) -> None:
        """Replace named steps just before encoding or just after decoding."""
        names = {step.name for step in steps}.union(remove)
        self.processors[:] = [p for p in self.processors if p.name not in names]
        for index, processor in enumerate(self.processors):
            if isinstance(processor, safetensor_encode.Processor):
                break
            if isinstance(processor, safetensor_decode.Processor):
                index += 1
                break
        else:
            index = len(self.processors)
        self.processors[index:index] = steps

    def process(self, data: Any) -> Any:
        """Pass each result to the next processor."""
        for processor in self.processors:
            data = processor.process(data)

        return data
