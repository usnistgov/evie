"""InputRequest payload/response schemas.

Each request ``kind`` pairs a payload (built by the runner) with a typed
response (supplied by a frontend via ``RunHandle.respond``).  Every kind
declares a default response so non-interactive runs (``--quick``) auto-answer
through the exact same code path.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class PreviewResponse:
    """Answer to a ``preview_decision`` request.

    action:
        ``accept`` — proceed with the current parameters;
        ``retry``  — re-segment the preview with ``new_seg_kw``;
        ``abort``  — cancel the run.
    """
    action: str = "accept"
    new_seg_kw: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        if self.action not in ("accept", "retry", "abort"):
            raise ValueError(f"invalid preview action: {self.action!r}")


@dataclass
class ConfirmResponse:
    """Answer to a ``confirm_expensive`` request."""
    proceed: bool = True


#: kind -> (response type, default response instance)
REQUEST_KINDS = {
    "preview_decision": (PreviewResponse, PreviewResponse("accept")),
    "confirm_expensive": (ConfirmResponse, ConfirmResponse(True)),
}


def default_response(kind: str):
    """Return the default response instance for *kind*."""
    return REQUEST_KINDS[kind][1]


def coerce_response(kind: str, response) -> Any:
    """Validate/coerce *response* for *kind*; dicts are lifted to the type."""
    rtype, _ = REQUEST_KINDS[kind]
    if isinstance(response, rtype):
        return response
    if isinstance(response, dict):
        return rtype(**response)
    raise TypeError(
        f"response for {kind!r} must be {rtype.__name__} or dict, "
        f"got {type(response).__name__}"
    )
