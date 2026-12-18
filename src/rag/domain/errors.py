from __future__ import annotations


class RagError(Exception):
    code = "RAG_ERROR"
    status_code = 500
    retryable = False

    def __init__(self, message: str, *, code: str | None = None, status_code: int | None = None, retryable: bool | None = None):
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        if retryable is not None:
            self.retryable = retryable


class UnauthorizedError(RagError):
    code = "UNAUTHENTICATED"
    status_code = 401


class ForbiddenError(RagError):
    code = "FORBIDDEN"
    status_code = 403


class NotFoundError(RagError):
    code = "NOT_FOUND"
    status_code = 404


class ConflictError(RagError):
    code = "CONFLICT"
    status_code = 409


class InvalidUploadError(RagError):
    code = "INVALID_UPLOAD"
    status_code = 422


class UnsupportedMediaError(RagError):
    code = "UNSUPPORTED_MEDIA_TYPE"
    status_code = 415


class UploadTooLargeError(RagError):
    code = "UPLOAD_TOO_LARGE"
    status_code = 413


class ValidationError(RagError):
    code = "VALIDATION_ERROR"
    status_code = 422


class OverloadedError(RagError):
    code = "OVERLOADED"
    status_code = 429


class UnavailableError(RagError):
    code = "UNAVAILABLE"
    status_code = 503


class DegradedError(RagError):
    code = "DEGRADED"
    status_code = 200


class AdmissionError(RagError):
    """Base for job/admission failures raised inside the worker."""


class PermanentIngestionError(AdmissionError):
    code = "PERMANENT_INGESTION_ERROR"

    def __init__(self, message: str, code: str = "PERMANENT_INGESTION_ERROR"):
        super().__init__(message, code=code)


class TransientIngestionError(AdmissionError):
    code = "TRANSIENT_INGESTION_ERROR"
    retryable = True

    def __init__(self, message: str, code: str = "TRANSIENT_INGESTION_ERROR"):
        super().__init__(message, code=code, retryable=True)


class LeaseLostError(AdmissionError):
    code = "LEASE_LOST"
