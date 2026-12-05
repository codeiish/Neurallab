"""Safe, stable public API failures; details stay in server logs."""
from .contracts import ErrorCode

STATUS = {"invalid_image": 400, "image_too_large": 413, "unknown_model": 404,
          "contract_mismatch": 409, "model_not_loaded": 503, "internal": 500}


class ServiceError(Exception):
    """Expected failure with a public message and a contract-defined status."""
    def __init__(self, code: ErrorCode, message: str):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = STATUS[code]
