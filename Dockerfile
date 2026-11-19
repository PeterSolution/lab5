FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir uv \
    && uv pip install --system --no-cache -r requirements.txt

COPY . .
COPY app/data/data_prep.py app/data/train.py app/data/evaluate.py ./
COPY .env.example ./

CMD ["python", "train.py"]