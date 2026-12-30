"""Exception types shared by every module."""


class ResumeIntelligenceError(Exception):
    """Base class: anything this project raises on purpose."""


class ConfigurationError(ResumeIntelligenceError):
    """Bad or missing configuration, credentials or model tag (exit code 2)."""


class InputError(ResumeIntelligenceError):
    """The input directory or a document in it cannot be used."""


class DocumentError(ResumeIntelligenceError):
    """A specific resume could not be read (recoverable per resume)."""


class ExtractionError(ResumeIntelligenceError):
    """The model answer could not be turned into a schema-valid resume."""


__all__ = [
    "ConfigurationError",
    "DocumentError",
    "ExtractionError",
    "InputError",
    "ResumeIntelligenceError",
]
