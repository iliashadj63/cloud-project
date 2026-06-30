# 1. Use a lightweight Python image
FROM python:3.9-slim

# 2. Define working directory
WORKDIR /app

# 3 & 4. Copy dependencies and install them
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy source code and the trained model
COPY . .

# 6. Expose port 8000
EXPOSE 8000

# 7. Run FastAPI application with Uvicorn
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]