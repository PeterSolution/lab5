import os
from pathlib import Path

from sklearn.datasets import load_wine


project_root = Path(__file__).resolve().parents[2]
data_dir = project_root / "data"
os.makedirs(data_dir, exist_ok=True)

df = load_wine(as_frame=True).frame
df.to_csv(data_dir / "wine.csv", index=False)
print(df.shape)
