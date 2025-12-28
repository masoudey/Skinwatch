def sha256_hex(value: str) -> str:
    import hashlib
    return hashlib.sha256(value.encode()).hexdigest()
