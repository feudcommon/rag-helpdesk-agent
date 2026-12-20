"""Domain exceptions and their mapping to HTTP responses.

Code deep in the pipeline raises meaningful exceptions (e.g. `LLMUnavailableError`).
One handler in `main.py` turns them into consistent JSON error bodies, so the frontend
always receives `{"error": {"code": ..., "message": ...}}` and can show a clear message.
"""


class AppError(Exception):
    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class ValidationFailedError(AppError):
    status_code = 422
    code = "validation_failed"


class DuplicateDocumentError(AppError):
    status_code = 409
    code = "duplicate_document"


class UnauthorizedError(AppError):
    status_code = 401
    code = "unauthorized"


class IngestionError(AppError):
    status_code = 422
    code = "ingestion_failed"


class LLMUnavailableError(AppError):
    status_code = 503
    code = "llm_unavailable"


class ConflictError(AppError):
    status_code = 409
    code = "conflict"


class PayloadTooLargeError(AppError):
    status_code = 413
    code = "payload_too_large"


class EmbeddingModelError(AppError):
    status_code = 503
    code = "embedding_unavailable"
