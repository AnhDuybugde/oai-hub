import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def notebook(cells):
    return {
        "cells": [
            {"cell_type": kind, "metadata": {}, "source": source.splitlines(True),
             **({"execution_count": None, "outputs": []} if kind == "code" else {})}
            for kind, source in cells
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }

CV_CONFIG = r"""# ===================== EDIT HERE FIRST =====================
from pathlib import Path
DATA_ROOT = Path("/kaggle/input/your-dataset")
TRAIN_PATH = None
PUBLIC_TEST_PATH = None
PRIVATE_TEST_PATH = None
TRAIN_IMAGE_DIR = None
PUBLIC_IMAGE_DIR = None
PRIVATE_IMAGE_DIR = None
TASK = "__TASK__"
IMAGE_COL = None
TARGET_COL = None
ID_COL = None
OUTPUT_DIR = Path("outputs") / TASK
CFG = {"seed": 42, "image_size": 224, "batch_size": 16, "epochs": 3,
       "lr": 3e-4, "val_ratio": .2, "num_workers": 2, "max_train_rows": None}
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# Set explicit paths/columns above only when auto-discovery is not correct.
# ============================================================
"""

CV_CODE = r"""import ast, random, re
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
def read_table(path):
    p, s = Path(path), Path(path).suffix.lower()
    if s == ".csv": return pd.read_csv(p)
    if s in {".jsonl", ".ndjson"}: return pd.read_json(p, lines=True)
    if s == ".json": return pd.read_json(p)
    if s in {".yaml", ".yml"}:
        import yaml
        return pd.DataFrame(yaml.safe_load(p.read_text(encoding="utf-8")))
    if s in {".parquet", ".pq"}: return pd.read_parquet(p)
    raise ValueError(f"Unsupported table format: {p}")
def discover(explicit, root, words):
    if explicit is not None: return Path(explicit)
    files = [p for p in Path(root).rglob("*") if p.suffix.lower() in {".csv",".jsonl",".ndjson",".json",".yaml",".yml",".parquet"}]
    files.sort(key=lambda p: (not any(w in p.name.lower() for w in words), len(p.parts)))
    if not files: raise FileNotFoundError(f"No annotation file below {root}")
    return files[0]
def column(df, chosen, names, required=True):
    if chosen and chosen in df.columns: return chosen
    lower = {str(c).lower(): c for c in df.columns}
    for name in names:
        if name in lower: return lower[name]
    if required: raise KeyError(f"Missing one of {names}; columns={list(df.columns)}")
    return None
def image_folder(explicit, root, table):
    if explicit is not None: return Path(explicit)
    candidates = []
    for base in [Path(table).parent, Path(root)]:
        for p in [base, *base.rglob("*")]:
            if p.is_dir() and any(x.is_file() and x.suffix.lower() in EXTS for x in list(p.iterdir())[:200]):
                candidates.append(p)
    if not candidates: raise FileNotFoundError(f"No image folder below {root}")
    return min(candidates, key=lambda p: len(p.parts))
def image_path(value, folder):
    raw = Path(str(value)); options = [raw, folder / raw, folder / raw.name]
    if not raw.suffix: options += [folder / (raw.name + x) for x in EXTS]
    for p in options:
        if p.exists(): return p
    matches = list(folder.rglob(raw.name))
    if matches: return matches[0]
    raise FileNotFoundError(f"Image not found: {value}")
seed_everything(CFG["seed"])
train_path = discover(TRAIN_PATH, DATA_ROOT, ("train", "annotation"))
test_path = discover(PUBLIC_TEST_PATH, DATA_ROOT, ("test", "public"))
train_df, test_df = read_table(train_path), read_table(test_path)
if CFG["max_train_rows"]: train_df = train_df.head(CFG["max_train_rows"])
IMAGE_COL = column(train_df, IMAGE_COL, ("image","image_id","file_name","filename","file","path","id"))
TARGET_COL = column(train_df, TARGET_COL, ("label","target","class","category","y","answer"))
ID_COL = column(test_df, ID_COL or IMAGE_COL, ("id","image_id","image","file_name","filename"), False)
TRAIN_IMAGE_DIR = image_folder(TRAIN_IMAGE_DIR, DATA_ROOT, train_path)
PUBLIC_IMAGE_DIR = image_folder(PUBLIC_IMAGE_DIR, DATA_ROOT, test_path)
print({"train": train_path, "test": test_path, "train_images": TRAIN_IMAGE_DIR, "test_images": PUBLIC_IMAGE_DIR, "target": TARGET_COL})

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
is_regression = TASK == "07_image_regression"
is_multilabel = TASK == "02_multilabel_classification"
def parse_value(value):
    if isinstance(value, (list, tuple, np.ndarray)): return list(value)
    if not is_multilabel: return value
    try: value = ast.literal_eval(str(value))
    except (ValueError, SyntaxError): value = re.split(r"[,;|]", str(value))
    return value if isinstance(value, (list, tuple)) else [value]
if is_regression: labels = None
elif is_multilabel: labels = sorted({str(x) for v in train_df[TARGET_COL] for x in parse_value(v)})
else: labels = sorted(train_df[TARGET_COL].dropna().map(str).unique())
label_to_id = None if labels is None else {x:i for i,x in enumerate(labels)}
train_tfms = transforms.Compose([transforms.Resize((CFG["image_size"],CFG["image_size"])), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
eval_tfms = transforms.Compose([transforms.Resize((CFG["image_size"],CFG["image_size"])), transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
class ImageRows(Dataset):
    def __init__(self, frame, folder, training=False):
        self.frame, self.folder, self.tfms = frame.reset_index(drop=True), folder, train_tfms if training else eval_tfms
    def __len__(self): return len(self.frame)
    def __getitem__(self, index):
        row = self.frame.iloc[index]
        x = self.tfms(Image.open(image_path(row[IMAGE_COL], self.folder)).convert("RGB"))
        if TARGET_COL not in row: return x, torch.tensor(0)
        value = parse_value(row[TARGET_COL])
        if is_regression: y = torch.tensor(float(value), dtype=torch.float32)
        elif is_multilabel:
            y = torch.zeros(len(labels))
            for item in value:
                if str(item) in label_to_id: y[label_to_id[str(item)]] = 1
        else: y = torch.tensor(label_to_id[str(value)], dtype=torch.long)
        return x, y
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 1 if is_regression else len(labels))
model.to(device)
loss_fn = nn.MSELoss() if is_regression else nn.BCEWithLogitsLoss() if is_multilabel else nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["lr"])
order = np.random.permutation(len(train_df)); cut = max(1, int(len(order)*(1-CFG["val_ratio"])))
tr, va = train_df.iloc[order[:cut]], train_df.iloc[order[cut:]]
train_loader = DataLoader(ImageRows(tr, TRAIN_IMAGE_DIR, True), CFG["batch_size"], True, num_workers=CFG["num_workers"])
val_loader = DataLoader(ImageRows(va, TRAIN_IMAGE_DIR), CFG["batch_size"], False, num_workers=CFG["num_workers"])
def run_epoch(loader, training):
    model.train(training); total = correct = n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device); z = model(x)
        loss = loss_fn(z.squeeze(-1) if is_regression else z, y)
        if training: optimizer.zero_grad(); loss.backward(); optimizer.step()
        total += loss.item()*len(x); n += len(x)
        if not is_regression:
            pred = (z.sigmoid() > .5) if is_multilabel else z.argmax(1)
            correct += ((pred == y.bool()).all(1) if is_multilabel else pred == y).sum().item()
    return total/max(n,1), None if is_regression else correct/max(n,1)
best = float("inf"); checkpoint_path = OUTPUT_DIR/"best_model.pth"; history = []
for epoch in range(CFG["epochs"]):
    train_loss, _ = run_epoch(train_loader, True); val_loss, val_acc = run_epoch(val_loader, False)
    row = {"epoch":epoch+1, "train_loss":train_loss, "val_loss":val_loss, "val_accuracy":val_acc}; history.append(row); print(row)
    if val_loss < best:
        best = val_loss; torch.save({"model":model.state_dict(), "labels":labels, "cfg":CFG}, checkpoint_path)
pd.DataFrame(history).to_csv(OUTPUT_DIR/"metrics.csv", index=False)
def predict(frame, folder):
    model.load_state_dict(torch.load(checkpoint_path, map_location=device)["model"]); model.eval()
    loader = DataLoader(ImageRows(frame, folder), CFG["batch_size"], False, num_workers=CFG["num_workers"]); output = []
    with torch.no_grad():
        for x, _ in loader: output.extend(model(x.to(device)).cpu().numpy())
    if is_regression: return [float(x[0]) for x in output]
    if is_multilabel: return ["|".join(labels[i] for i,flag in enumerate(row > 0) if flag) for row in np.asarray(output)]
    return [labels[int(x.argmax())] for x in output]
def save_output(frame, folder, path):
    result = frame.copy(); result["prediction"] = predict(frame, folder); result.to_csv(path, index=False); print("saved:", path)
save_output(test_df, PUBLIC_IMAGE_DIR, OUTPUT_DIR/"public_submission.csv")
if PRIVATE_TEST_PATH is not None:
    private_path = discover(PRIVATE_TEST_PATH, DATA_ROOT, ("private","test")); private_df = read_table(private_path)
    private_dir = image_folder(PRIVATE_IMAGE_DIR, DATA_ROOT, private_path); save_output(private_df, private_dir, OUTPUT_DIR/"private_submission.csv")
"""

NLP_CONFIG = r"""# ===================== EDIT HERE FIRST =====================
from pathlib import Path
DATA_ROOT = Path("/kaggle/input/your-dataset")
TRAIN_PATH = None; PUBLIC_TEST_PATH = None; PRIVATE_TEST_PATH = None
TASK = "__TASK__"; TEXT_COL = None; TARGET_COL = None; TEXT_PAIR_COL = None; ID_COL = None
OUTPUT_DIR = Path("outputs") / TASK
CFG = {"seed": 42, "val_ratio": .2, "max_features": 50000, "ngram_range": (1, 2)}
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# Set explicit paths/columns above only when automatic discovery is not correct.
"""

NLP_CODE = r"""import ast, random, re
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
def read_table(path):
    p, s = Path(path), Path(path).suffix.lower()
    if s == ".csv": return pd.read_csv(p)
    if s in {".jsonl",".ndjson"}: return pd.read_json(p, lines=True)
    if s == ".json": return pd.read_json(p)
    if s in {".yaml",".yml"}:
        import yaml
        return pd.DataFrame(yaml.safe_load(p.read_text(encoding="utf-8")))
    if s in {".parquet",".pq"}: return pd.read_parquet(p)
    raise ValueError(p)
def discover(explicit, root, words):
    if explicit is not None: return Path(explicit)
    files = [p for p in Path(root).rglob("*") if p.suffix.lower() in {".csv",".jsonl",".ndjson",".json",".yaml",".yml",".parquet"}]
    files.sort(key=lambda p: (not any(w in p.name.lower() for w in words), len(p.parts)))
    if not files: raise FileNotFoundError(root)
    return files[0]
def column(df, configured, names, required=True):
    if configured and configured in df.columns: return configured
    lookup = {str(c).lower(): c for c in df.columns}
    for name in names:
        if name in lookup: return lookup[name]
    if required: raise KeyError(f"Missing one of {names}; columns={list(df.columns)}")
    return None
random.seed(CFG["seed"]); np.random.seed(CFG["seed"])
train_path = discover(TRAIN_PATH, DATA_ROOT, ("train","labeled")); test_path = discover(PUBLIC_TEST_PATH, DATA_ROOT, ("test","public"))
train_df, test_df = read_table(train_path), read_table(test_path)
TEXT_COL = column(train_df, TEXT_COL, ("text","input","sentence","question","document","content"))
TARGET_COL = column(train_df, TARGET_COL, ("label","target","class","output","answer","score"))
TEXT_PAIR_COL = column(train_df, TEXT_PAIR_COL, ("text_pair","sentence2","hypothesis","second_text"), False)
ID_COL = column(test_df, ID_COL, ("id","index","sample_id"), False)
def texts(frame):
    left = frame[TEXT_COL].fillna("").astype(str)
    return left if not TEXT_PAIR_COL else left + " [SEP] " + frame[TEXT_PAIR_COL].fillna("").astype(str)
is_regression = TASK == "05_text_regression"; is_multilabel = TASK == "02_multilabel_text_classification"
def parse_labels(value):
    try: value = ast.literal_eval(str(value))
    except (ValueError, SyntaxError): value = re.split(r"[,;|]", str(value))
    return [str(x).strip() for x in (value if isinstance(value,(list,tuple)) else [value]) if str(x).strip()]
vectorizer = TfidfVectorizer(max_features=CFG["max_features"], ngram_range=CFG["ngram_range"], sublinear_tf=True)
X = vectorizer.fit_transform(texts(train_df)); idx = np.arange(len(train_df)); tr, va = train_test_split(idx, test_size=CFG["val_ratio"], random_state=CFG["seed"])
if is_regression:
    labels = None; y = train_df[TARGET_COL].astype(float).to_numpy(); model = Ridge(alpha=1.0)
elif is_multilabel:
    labels = sorted({z for v in train_df[TARGET_COL] for z in parse_labels(v)}); pos = {z:i for i,z in enumerate(labels)}; y = np.zeros((len(train_df),len(labels)))
    for i,v in enumerate(train_df[TARGET_COL]):
        for z in parse_labels(v):
            if z in pos: y[i,pos[z]] = 1
    model = OneVsRestClassifier(LogisticRegression(max_iter=500))
else:
    labels = sorted(train_df[TARGET_COL].dropna().map(str).unique()); pos = {z:i for i,z in enumerate(labels)}; y = train_df[TARGET_COL].map(lambda z: pos[str(z)]).to_numpy(); model = LogisticRegression(max_iter=500)
model.fit(X[tr], y[tr]); prediction = model.predict(X[va])
if is_regression: metrics = {"mae":mean_absolute_error(y[va],prediction), "rmse":mean_squared_error(y[va],prediction)**.5}
elif is_multilabel: metrics = {"micro_f1":f1_score(y[va],prediction,average="micro",zero_division=0)}
else: metrics = {"accuracy":accuracy_score(y[va],prediction), "macro_f1":f1_score(y[va],prediction,average="macro",zero_division=0)}
print(metrics)
import joblib
checkpoint_path = OUTPUT_DIR/"best_model.joblib"; joblib.dump({"model":model,"vectorizer":vectorizer,"labels":labels}, checkpoint_path)
pd.DataFrame([metrics]).to_csv(OUTPUT_DIR/"metrics.csv", index=False)
def predict(frame):
    prediction = model.predict(vectorizer.transform(texts(frame)))
    if is_regression: return prediction.tolist()
    if is_multilabel: return ["|".join(labels[i] for i,flag in enumerate(row > .5) if flag) for row in prediction]
    return [labels[int(x)] for x in prediction]
def save_output(frame, path):
    ids = frame[ID_COL] if ID_COL and ID_COL in frame else np.arange(len(frame))
    pd.DataFrame({"id":ids, "prediction":predict(frame)}).to_csv(path, index=False); print("saved:", path)
save_output(test_df, OUTPUT_DIR/"public_submission.csv")
if PRIVATE_TEST_PATH is not None: save_output(read_table(PRIVATE_TEST_PATH), OUTPUT_DIR/"private_submission.csv")
"""

def write(path, config, code):
    task = path.stem
    config = config.replace('TASK = "__TASK__"', f"TASK = {task!r}")
    title = task.replace("_", " ").title()
    cells = [("markdown", f"# {title}\n\nComplete end-to-end baseline: data discovery, preprocessing, model, training, validation metrics, checkpoint, public inference and private inference.\n"), ("code", config), ("code", code)]
    path.write_text(json.dumps(notebook(cells), ensure_ascii=False, indent=1), encoding="utf-8")

for path in sorted((ROOT / "CV").glob("*.ipynb")):
    if path.name != "05_instance_segmentation.ipynb": write(path, CV_CONFIG, CV_CODE)
for path in sorted((ROOT / "NLP").glob("*.ipynb")):
    write(path, NLP_CONFIG, NLP_CODE)
print("Generated complete CV/NLP notebooks; preserved CV/05_instance_segmentation.ipynb")

