"""Failures that interrupt a model judgment."""


class ParseFailure(Exception):
    pass


class PendingCase(BaseException):
    """Transport failure must not be converted to a semantic negative."""
