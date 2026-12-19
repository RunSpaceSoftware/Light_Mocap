"""User-facing errors. Messages are written to be shown as-is in the UI/CLI."""


class MocapError(Exception):
    """Base class for errors with a message meant for the end user."""


class UnsupportedCodecError(MocapError):
    pass


class NoPersonError(MocapError):
    pass


class PersonLeftFrameError(MocapError):
    pass


class LowConfidenceError(MocapError):
    pass


class MemoryLimitError(MocapError):
    pass


class MissingModelError(MocapError):
    pass


# Non-fatal: a run can finish with this condition. Carries metrics for messages.
class QualityWarning(MocapError):
    def __init__(self, message: str, *, missing_frames: int = 0, total_frames: int = 0,
                 category: str = "quality"):
        super().__init__(message)
        self.message = message
        self.missing_frames = missing_frames
        self.total_frames = total_frames
        # machine-readable kind for the GUI ("camera", "camera_static", ...)
        self.category = category

    def __str__(self) -> str:
        return self.message

    def __reduce__(self):
        # picklable across processes: Exception.__reduce__ only keeps args
        return (type(self), (self.message,),
                {"missing_frames": self.missing_frames, "total_frames": self.total_frames,
                 "category": self.category})
