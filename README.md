# How to Run

- [Option 1: Mac / Linux](#option-1-mac--linux)
- [Option 2: Windows (PowerShell)](#option-2-windows-powershell)

---

## Option 1: Mac / Linux

### 1. Clone

```sh
git clone https://github.com/DalfoDev/cecs456-project.git
cd cecs456-project
```

### 2. Set up

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 3. Download and prepare the data

```sh
python fer_data.py
```

### 4. Quick test

```sh
FER_SMOKE_TEST=1 python -m nbconvert --to html --execute --ExecutePreprocessor.timeout=-1 --output-dir results/smoke/executed custom_cnn.ipynb resnet.ipynb
```

### 5. Full run

```sh
python -m nbconvert --to html --execute --ExecutePreprocessor.timeout=-1 --output-dir results/executed custom_cnn.ipynb resnet.ipynb
```

---

## Option 2: Windows (PowerShell)

### 1. Clone

```powershell
git clone https://github.com/DalfoDev/cecs456-project.git
cd cecs456-project
```

### 2. Set up

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 3. Download and prepare the data

```powershell
python fer_data.py
```

### 4. Quick test

```powershell
$env:FER_SMOKE_TEST = "1"
python -m nbconvert --to html --execute --ExecutePreprocessor.timeout=-1 --output-dir results/smoke/executed custom_cnn.ipynb resnet.ipynb
Remove-Item Env:FER_SMOKE_TEST
```

### 5. Full run

```powershell
python -m nbconvert --to html --execute --ExecutePreprocessor.timeout=-1 --output-dir results/executed custom_cnn.ipynb resnet.ipynb
```