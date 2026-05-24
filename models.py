from dataclasses import dataclass
from typing import Literal

CategoryType = Literal["faq", "technical", "complaint", "escalation", "vision"]

@dataclass
class Message:
    role: Literal["system", "user", "assistant"]
    content: str

@dataclass
class AssistantResponse:
    text: str
    category: CategoryType
    from_cache: bool
    provider: str
    latency_seconds: float