"""
Main FastAPI Application Entrypoint.
"""
from fastapi import FastAPI
from app.api.salary_routes import router as salary_router

app = FastAPI(
    title="Salary Evaluator AI API",
    description="A microservice to predict developer salaries",
    version="1.0.0"
)

# Register routes
app.include_router(salary_router, prefix="", tags=["Salary"])

@app.get("/")
def health():
    """Healthcheck endpoint."""
    return {"status": "salary model running"}