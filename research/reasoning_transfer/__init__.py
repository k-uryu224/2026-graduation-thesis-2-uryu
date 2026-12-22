"""Research theme 2: independent data contracts (stage 34-1)."""
from .validation import validate, validate_episode, ValidationError

SCHEMA_VERSION = "1.0"
CLASSIFICATION_VERSION = "1.0"
__all__ = ["validate", "validate_episode", "ValidationError"]
