"""llm-replay: record LLM API calls once, replay them forever.

Quick start::

    from llm_replay import replay

    @replay("summarise")
    def test_summary():
        assert "cat" in summarise("The cat sat on the mat.")

The first run calls the real API and saves ``tests/cassettes/summarise.yaml``;
every later run replays it: fast, deterministic and free.
"""

from .api import replay, reset_defaults, set_defaults
from .cassette import Cassette, Interaction, RecordedRequest, RecordedResponse, Usage
from .config import (
    DEFAULT_IGNORE_FIELDS,
    DEFAULT_MATCH_ON,
    DEFAULT_SCRUB_HEADERS,
    Mode,
    ReplayConfig,
)
from .errors import CassetteFormatError, CassetteMissError, LLMReplayError
from .matcher import ISO_DATETIME_PATTERN, TOOL_CALL_ID_PATTERN, UUID_PATTERN, RequestMatcher
from .scrub import Scrubber
from .transport import AsyncReplayTransport, ReplayTransport, cassette_path

__version__ = "0.2.0"

__all__ = [
    "DEFAULT_IGNORE_FIELDS",
    "DEFAULT_MATCH_ON",
    "DEFAULT_SCRUB_HEADERS",
    "ISO_DATETIME_PATTERN",
    "TOOL_CALL_ID_PATTERN",
    "UUID_PATTERN",
    "AsyncReplayTransport",
    "Cassette",
    "CassetteFormatError",
    "CassetteMissError",
    "Interaction",
    "LLMReplayError",
    "Mode",
    "RecordedRequest",
    "RecordedResponse",
    "ReplayConfig",
    "ReplayTransport",
    "RequestMatcher",
    "Scrubber",
    "Usage",
    "__version__",
    "cassette_path",
    "replay",
    "reset_defaults",
    "set_defaults",
]
