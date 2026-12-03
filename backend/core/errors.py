class CoreError(ValueError):
    """Error esperado (dato inválido, recurso inexistente...).

    `code` es estable y el frontend lo traduce; `message` es la explicación
    en inglés que se muestra si no hay traducción.
    """

    def __init__(self, code: str, message: str, status: int = 400, **params):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.params = params
