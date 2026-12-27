class RAGError(Exception):
    """Base class for errors this library raises on purpose."""


class EmptyIndexError(RAGError):
    """There is nothing to search yet."""


class IndexFormatError(RAGError):
    """A saved index is missing, damaged or from an incompatible version."""
