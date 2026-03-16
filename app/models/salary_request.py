"""
Pydantic Request Models.
"""
from pydantic import BaseModel
from typing import List

class SalaryRequest(BaseModel):
    """
    Model schema for salary prediction requests.
    """
    years_experience: float
    country: str
    role: str
    org_size: str
    skills: List[str]
    currency: str
