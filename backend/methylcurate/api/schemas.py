from pydantic import BaseModel


class FilePayload(BaseModel):
    name: str
    content: str
