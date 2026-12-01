"""What evie's commands print first: the AI notice, and output that cannot crash.

Two things every command needs before it prints anything.

``AI_NOTICE`` is printed when the terminal interface (``python -m evie``)
or the dashboard (``python -m evie.gui``) starts.  Both were built with
agentic AI models as wrappers around the library, and their results should
be checked independently.  The same text opens ``python/evie/README.md``.

``tolerate_unencodable_output`` keeps a command alive when its output cannot
encode a character.  On Windows, output sent to a file or a pipe uses the
system code page (cp1252 in the US) unless UTF-8 mode is on, and printing a
character outside it raises ``UnicodeEncodeError``.  evie's own messages
are plain ASCII, but a help page's math (``r <= d(n_re - d)`` written with
symbols) and the user's own paths and file names (a folder named
``C:\\Users\\Lukasz`` with its Polish L) are not.  The commands write such a
character as its escape code (``\\u2265`` for the greater-or-equal sign)
instead of crashing, as Python already does on ``stderr``: nothing is lost,
and the output stays plain ASCII.  A console is never affected: Python
writes to it in UTF-16.
"""

import sys
import textwrap

AI_NOTICE = (
    "The terminal interface (python -m evie) and the web dashboard "
    "(python -m evie.gui) are supplemental tools. They were created as "
    "wrappers around the evie library using agentic AI models. Verify their "
    "results independently, for example by calling the library functions "
    "directly or with the MATLAB implementation."
)


def ai_notice(width: int = 72, indent: str = "  ") -> str:
    """``AI_NOTICE`` wrapped for a terminal, every line indented.

    A command is never split across lines, so it can be copied as printed.
    """
    glue = "\x00"
    text = AI_NOTICE.replace("python -m ", f"python{glue}-m{glue}")
    wrapped = textwrap.fill(text, width=width, initial_indent=indent,
                            subsequent_indent=indent)
    return wrapped.replace(glue, " ")


def tolerate_unencodable_output(stream=None) -> None:
    """Make *stream* (default ``sys.stdout``) escape what it cannot encode.

    Only a stream whose encoding is not UTF-8 changes, and only its error
    handler, to ``backslashreplace``: the encoding stays what the user's
    shell expects.  An escape code keeps the character, where ``?`` would
    lose it (the owner, 2026-11-30: escape codes are the better convention).
    ``stderr`` needs nothing, since Python already writes it this way.
    A stream that cannot be reconfigured (a test's capture object, say) is
    left as it is.
    """
    stream = sys.stdout if stream is None else stream
    encoding = (getattr(stream, "encoding", None) or "").lower()
    if encoding.replace("-", "").replace("_", "").startswith("utf"):
        return
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is None:
        return
    try:
        reconfigure(errors="backslashreplace")
    except (AttributeError, OSError, ValueError):
        pass
