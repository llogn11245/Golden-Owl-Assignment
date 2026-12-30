"""Semantic extraction: document text in, schema-valid resume out.

The model decides what each piece of text *is* (company, degree, skill). Python
only does the deterministic work around it: prompt assembly, JSON parsing,
normalisation and schema validation.
"""

from .information_extractor import (
    AnswerCache,
    ExtractionResult,
    InformationExtractor,
    empty_resume,
    extract_document,
)
from .llm_client import LLMClient, LLMResponse, estimate_cost, is_off_peak
from .output_parser import parse_json_object, parse_or_raise
from .prompt_builder import Prompt, PromptBuilder, parse_sections, to_gemini_schema
from .schema_validator import load_schema, normalize, validate, validate_and_normalize

__all__ = [
    "AnswerCache",
    "ExtractionResult",
    "LLMClient",
    "InformationExtractor",
    "LLMResponse",
    "Prompt",
    "PromptBuilder",
    "empty_resume",
    "estimate_cost",
    "extract_document",
    "is_off_peak",
    "load_schema",
    "normalize",
    "parse_json_object",
    "parse_or_raise",
    "parse_sections",
    "to_gemini_schema",
    "validate",
    "validate_and_normalize",
]
