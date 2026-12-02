# Starter code: K-means + GLCM + ReliefF + SVM cho GastroEndoNet

## 1. Cau truc thu muc

Dat hai thu muc anh goc (khong gom anh augmentation) nhu sau:

```text
project/
├── data/
│   └── original/
│       ├── GERD/
│       │   ├── image_001.jpg
│       │   └── ...
│       └── GERD_Normal/
│           ├── image_001.jpg
│           └── ...
├── outputs/
├── extract_features.py
├── train_svm.py
└── requirements.txt
```

Neu ten thu muc cua ban la `GERD Normal` (co dau cach), code van nhan dien duoc.

**Quan trong:** GastroEndoNet Version 3 co 4.006 anh goc va 24.036 anh tinh ca cac ban augmentation. De tranh ro ri du lieu, truoc tien hay tach rieng anh goc vao `data/original`. Khong trộn anh goc va anh augmentation roi chia ngau nhien train/test.

## 2. Tao moi truong va cai thu vien

Nen dung Python 3.10 hoac 3.11. Mo terminal tai thu muc project va chay:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Cai thu vien:

```bash
pip install -r requirements.txt
```

## 3. Trich xuat dac trung

```bash
python extract_features.py --data data/original --output outputs/features.csv
```

Code se trich xuat:

- K-means tren khong gian mau CIELAB: ty le va tam cua 3 cum mau.
- GLCM: contrast, dissimilarity, homogeneity, energy, correlation va ASM.

Anh duoc resize ve 256 x 256 trong qua trinh trich xuat de giam thoi gian tinh toan. Dataset goc da duoc cong bo o kich thuoc 512 x 512.

## 4. Huan luyen va danh gia SVM

```bash
python train_svm.py
```

Code chia du lieu theo ty le xap xi 70% train, 15% validation, 15% test; dung validation de chon C va gamma; sau do fit lai tren train + validation va danh gia mot lan tren test.

ReliefF chi duoc fit tren train trong qua trinh chon tham so, sau do fit lai tren train + validation truoc danh gia test.

Ket qua duoc luu trong `outputs/model/`.

## 5. Ghi chu khoa hoc

- Day la ban tai hien thu nghiem co ban, khong phai toan bo luan van goc.
- K-means + GLCM + ReliefF + SVM la nhanh dau de bat dau.
- Gray World trong code la ban don gian va dang tat mac dinh. Co the bat `USE_GRAY_WORLD = True` trong `extract_features.py` de so sanh, nhung can ghi ro day la mot bien the thi nghiem.
- Chua trien khai Mean Shift + SLIC + Tamura + Gabor. Nen chi them nhanh nay sau khi pipeline dau tien chay dung.
- Dataset cong bo anh theo lop, khong duoc mac dinh la co patient ID. Neu khong co patient ID thi chia stratified theo anh chi la phuong an tam; can ghi ro gioi han nguy co anh cung ca benh nhan xuat hien o nhieu tap.
- Ket qua tren GastroEndoNet khong the so sanh truc tiep voi accuracy cua luan van goc vi khac du lieu va khac bai toan.
