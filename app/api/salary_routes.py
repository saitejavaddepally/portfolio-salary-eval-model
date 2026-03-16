"""
Salary API Routes.
"""
from fastapi import APIRouter, Depends
from app.models.salary_request import SalaryRequest
from app.services.salary_service import SalaryService

router = APIRouter()

def get_salary_service() -> SalaryService:
    """Dependency injection provider for SalaryService."""
    return SalaryService()

@router.post("/predict-salary")
def predict_salary(
    request: SalaryRequest, 
    salary_service: SalaryService = Depends(get_salary_service)
):
    """
    Predicts the expected salary for a software engineering role 
    given provided experience, country, role type, etc.
    """
    return salary_service.predict_salary(request)
