"""Phase 2: visual & motion engine (Phase 1 audio + timestamps -> final documentary video)."""

from .config import VideoConfig, build_video_config, load_video_config_file
from .engine import VideoEngine, VideoError, VideoResult
from .timeline import TimelineError, VideoTimeline, load_timeline

__all__ = [
    "VideoConfig", "VideoEngine", "VideoError", "VideoResult", "VideoTimeline", "TimelineError",
    "build_video_config", "load_timeline", "load_video_config_file",
]
