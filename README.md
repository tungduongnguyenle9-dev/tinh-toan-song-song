# Parallelizing Random Forest Training for Large-Scale Classification using Python (`mpi4py` and `Numba`)

Dự án báo cáo & mã nguồn thực nghiệm học phần **Tính toán song song (TTSS)** — Khoa Toán - Cơ - Tin học, Trường Đại học Khoa học Tự nhiên (ĐHQGHN).

## Cấu trúc thư mục

```text
D:\Tính toán song song\
├── 435.pdf                  # Tài liệu tham khảo gốc (Kassymbek & Rakhimzhanova, 2023)
├── data/
│   ├── covtype.data.gz      # Bộ dữ liệu thực tế UCI Forest Covertype (581,012 mẫu, 54 đặc trưng, 7 lớp)
│   └── covtype.npz          # Bộ đệm nhị phân tự động sinh khi chạy
├── src/
│   ├── datasets.py          # Bộ sinh dữ liệu đa lớp quy mô lớn & bộ nạp UCI Covertype
│   ├── rf_pure_python.py    # Baseline Python thuần (đối chứng chi phí thông dịch)
│   ├── tree_numba.py        # Hạt nhân Histogram CART biên dịch LLVM JIT (SoA, Feature-Major, SplitMix64)
│   ├── forest_mpi.py        # Huấn luyện & suy luận song song lai mpi4py + Numba (Bcast / MPI-3 SHM / Static / Dynamic)
│   ├── benchmark_suite.py   # Kịch bản chạy tự động toàn bộ 5 nhóm thực nghiệm HPC
│   └── plot_results.py      # Sinh 6 biểu đồ độ phân giải 300 DPI cho báo cáo LaTeX
├── results/
│   └── benchmark_results.json  # Kết quả đo thực nghiệm đầy đủ (JSON)
├── bao_cao/
│   ├── main.tex             # Tệp LaTeX chính (chuẩn mẫu HUS)
│   ├── main.pdf             # Báo cáo PDF đã biên dịch hoàn chỉnh
│   ├── chapters/            # Các chương 00 -> 05
│   └── images/              # Logo HUS & 6 biểu đồ thực nghiệm
└── slide/
    ├── presentation.tex     # Tệp XeLaTeX Beamer 16:9 (16 slides)
    └── presentation.pdf     # Slide thuyết trình PDF đã biên dịch hoàn chỉnh
```

## Hướng dẫn tái lập thực nghiệm

### 1. Yêu cầu môi trường (Windows)
- **Microsoft MPI (MS-MPI v10.1+)**: `winget install Microsoft.msmpi`
- **Thư viện Python (Python 3.10+)**:
  ```powershell
  pip install numpy scipy scikit-learn numba mpi4py psutil matplotlib
  ```

### 2. Chạy thử một cấu hình đơn lẻ bằng `mpiexec`
```powershell
# Pure MPI + MPI-3 Shared Memory (4 ranks x 1 thread) trên UCI Covertype
& "C:\Program Files\Microsoft MPI\Bin\mpiexec.exe" -n 4 python src\forest_mpi.py `
    --dataset covtype --n-trees 64 --max-depth 14 --numba-threads 1 `
    --parallel-mode seq --data-mode shm --schedule static

# Hybrid-A (2 MPI ranks x 4 Numba threads) trên Synthetic 400k
& "C:\Program Files\Microsoft MPI\Bin\mpiexec.exe" -n 2 python src\forest_mpi.py `
    --dataset synthetic --n-samples 400000 --n-trees 64 --max-depth 12 `
    --numba-threads 4 --parallel-mode tree_par --data-mode shm --schedule static
```

### 3. Chạy toàn bộ bộ benchmark và sinh lại biểu đồ
```powershell
python src\benchmark_suite.py
python src\plot_results.py
```

### 4. Biên dịch lại báo cáo và slide thuyết trình LaTeX sang PDF
```powershell
# Báo cáo
cd bao_cao
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex

# Slide thuyết trình (XeLaTeX)
cd ..\slide
xelatex -interaction=nonstopmode presentation.tex
xelatex -interaction=nonstopmode presentation.tex
```
