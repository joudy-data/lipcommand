"""Errors the API maps to HTTP status codes."""


class InputError(Exception):
    """The client sent a clip we refuse to process."""


class NotAVideo(InputError):
    pass


class ClipTooLarge(InputError):
    pass


class ClipTooLong(InputError):
    pass


class NoFace(InputError):
    """Too few frames with a face: the lips cannot be followed."""


class DuplicateName(Exception):
    """A command with this name already exists."""


class NotEnoughSamples(Exception):
    """Training needs more recorded samples."""
