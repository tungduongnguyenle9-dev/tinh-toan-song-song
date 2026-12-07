# 2D-HistRF: Song song hóa Huấn luyện và Suy luận Random Forest Quy mô Lớn bằng Python (`mpi4py` + `Numba`)

Dự án mã nguồn, bộ kiểm thử, kịch bản thực nghiệm HPC và báo cáo học phần **Tính toán song song (TTSS)** — Khoa Toán - Cơ - Tin học, Trường Đại học Khoa học Tự nhiên, Đại học Quốc gia Hà Nội (ĐHQGHN).

## Tổng quan kiến trúc 2D-HistRF

**2D-HistRF** (*Two-Dimensional Histogram Random Forest*) là bộ máy huấn luyện và suy luận Random Forest phân tán/lai hoàn toàn bằng Python, kết hợp **`mpi4py`** (giao tiếp phân tán, MPI-3 Shared Memory và MPI-3 RMA một chiều) với **`Numba`** (biên dịch LLVM JIT và đa luồng `prange`), bảo đảm **tính tất định tuyệt đối từng bit (MD5 identical)** trên mọi kiến trúc song song:

1. **Tiền xử lý lượng tử hóa phân tán (`B = 256`):** Phác thảo chỉ số toàn cục tất định, chuyển vị cột đặc trưng bằng `MPI.Alltoallv`, tính ngưỡng phân vị song song trên $D/P$ đặc trưng và đồng bộ qua `MPI.Allgatherv`, cho phép lượng tử hóa sang bố cục `Feature-Major uint8` `(D, N)` để huấn luyện và `Row-Major uint8` `(N, D)` để suy luận.
2. **Lõi Histogram CART tối ưu (`Numba @njit`):**
   - **Weighted `Poisson(1)` Bootstrap** qua hàm băm không trạng thái `SplitMix64` (giảm lượng mẫu hoạt động tại gốc xuống $\approx 63{,}2\%$ và đồng bộ trọng số theo chỉ số hàng toàn cục).
   - **Nhánh rút gọn `eff_bins`** chỉ duyệt đúng số ngăn hiệu dụng của từng đặc trưng, tránh quét các ngăn dư trên thuộc tính rời rạc/nhị phân.
   - **Đóng gói Compact CSR & suy luận Cache-Blocked Tree-Outer (`block_size = 512`)** giữ từng cây nóng trong bộ nhớ đệm L1/L2 trước khi cộng xác suất phân tán qua `MPI.Reduce`.
3. **Năm chế độ song song (`--arch`) trên cùng một mã nguồn:**
   - `model_static`: Chia tĩnh tập cây trên $P$ tiến trình; hỗ trợ phân phối dữ liệu qua MPI-3 Shared Memory (`--data-mode shm`, một bản sao vật lý mỗi nút) hoặc `MPI.Bcast` (`--data-mode bcast`).
   - `model_rma`: Cân bằng tải động không khóa bằng **MPI-3 RMA `Fetch_and_op`** trên cửa sổ nguyên tử (`MPI.Win.Allocate`), trong đó **tất cả $P$ tiến trình (kể cả Rank 0)** cùng tham gia xây dựng cây.
   - `model_mw`: Mô hình Master-Worker hai chiều truyền thống (`MPI.ANY_SOURCE`, Rank 0 chỉ điều phối và xây dựng 0 cây) dùng để đối chứng hiệu quả với `model_rma`.
   - `data_allreduce`: Phân mảnh dữ liệu theo chiều ngang (`1/P` mẫu trên mỗi tiến trình) và huấn luyện đồng loạt theo từng mức cây gom lô (`--batch-size`, `--max-frontier`) qua `MPI.Allreduce`.
   - `hybrid_2d`: Lưới tiến trình 2 chiều **$P_{\text{ens}} \times P_{\text{data}}$** (với $P_{\text{ens}} \times P_{\text{data}} = P$ MPI ranks) kết hợp tùy chọn với $T$ luồng `Numba` (`--numba-threads`), cân bằng đồng thời giữa dung lượng RAM trên mỗi nút và lưu lượng truyền thông `Allreduce`.

## Cấu trúc thư mục

```text
tinh-toan-song-song/
├── data/
│   ├── covtype.data.gz          # Bộ dữ liệu UCI Forest Covertype (581,012 mẫu, 54 đặc trưng, 7 lớp)
│   └── covtype.npz              # Bộ đệm nhị phân tự động sinh ở lần chạy đầu tiên
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py         # Sinh dữ liệu tổng hợp theo mảnh bit-exact, nạp Covertype, lượng tử hóa Alltoallv
│   ├── kernels_numba.py         # Lõi SplitMix64/Poisson(1), Histogram CART (eff_bins), CSR, Cache-Blocked Inference, Subspace Subtraction, Frontier Allreduce
│   ├── rf_engine.py             # Bộ máy MPI + Numba hỗ trợ 5 kiến trúc (--arch), đo RSS/USS, xuất RESULT_JSON
│   ├── test_correctness.py      # Bộ kiểm thử pytest xác minh đồng nhất MD5 trên cả 5 --arch và trừ biểu đồ
│   ├── run_benchmarks.py        # Kịch bản chạy tự động 6 nhóm thực nghiệm HPC (lưu results/benchmark_results.json)
│   └── plot_figures.py          # Sinh các biểu đồ hiệu năng độ phân giải cao cho báo cáo
├── results/
│   └── benchmark_results.json   # Dữ liệu kết quả thực nghiệm (JSON)
├── bao_cao/
│   ├── main.tex                 # Tệp LaTeX chính (mẫu HUS)
│   ├── main.pdf                 # Báo cáo PDF sau khi biên dịch
│   ├── chapters/                # Các chương 00_loi_mo_dau.tex -> 05_ket_luan.tex
│   └── images/                  # Logo HUS (hus-logo.png) và các biểu đồ thực nghiệm
├── slide/
│   └── presentation.tex         # Slide thuyết trình Beamer (XeLaTeX)
└── README.md
```

## Cài đặt môi trường

### 1. macOS / Linux (`micromamba` hoặc `conda` + OpenMPI)

Khuyến nghị cài đặt `openmpi` và `mpi4py` đồng bộ từ kênh `conda-forge` để tránh xung đột thư viện động:

```bash
# Tạo môi trường với micromamba (hoặc thay bằng conda)
micromamba create -n ttss-rf -c conda-forge \
    python=3.11 openmpi mpi4py numba numpy scipy scikit-learn psutil matplotlib pytest -y
micromamba activate ttss-rf
```

Thiết lập biến môi trường ngăn xung đột đa luồng BLAS ngầm khi chạy MPI:

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
```

> **Lưu ý với OpenMPI khi chạy số rank vượt số nhân vật lý (ví dụ `P = 12` hoặc `16` trên CPU 8 nhân):**
> Thêm cờ `--oversubscribe` cho `mpiexec` hoặc xuất biến:
> ```bash
> export OMPI_MCA_rmaps_base_oversubscribe=1
> export PRTE_MCA_rmaps_default_mapping_policy=:OVERSUBSCRIBE
> ```

### 2. Windows (Microsoft MPI — `MS-MPI`)

1. Cài đặt Microsoft MPI (MS-MPI Runtime + SDK từ phiên bản v10.1 trở lên):
   ```powershell
   winget install Microsoft.msmpi
   ```
2. Cài đặt các gói Python (Python 3.10+):
   ```powershell
   pip install numpy scipy scikit-learn numba mpi4py psutil matplotlib pytest
   ```
   *(Hoặc dùng `conda`/`micromamba` với kênh `conda-forge` cài `msmpi` và `mpi4py`).*

## Kiểm thử tính đúng đắn (`pytest`)

Chạy bộ kiểm thử tự động để xác minh tính đồng nhất từng bit của bộ sinh dữ liệu phân mảnh, phép trừ biểu đồ (`Histogram Subtraction`) và sự trùng khớp tuyệt đối về cấu trúc nút, độ chính xác, Macro-F1 và mã băm **MD5** trên cả 5 kiến trúc `--arch`:

```bash
pytest -v src/test_correctness.py
```

## Chạy bộ máy `src/rf_engine.py` trên cả 5 kiến trúc

### Các tham số dòng lệnh chính của `src/rf_engine.py`

| Tham số | Giá trị hợp lệ / Kiểu | Mặc định | Mô tả |
| :--- | :--- | :--- | :--- |
| `--arch` | `model_static`, `model_rma`, `model_mw`, `data_allreduce`, `hybrid_2d` | `model_rma` | Chọn kiến trúc song song hóa |
| `--dataset` | `synthetic`, `covtype` | `synthetic` | Tập dữ liệu huấn luyện & kiểm thử |
| `--data-dir` | đường dẫn thư mục | `data/` | Thư mục chứa `covtype.data.gz` / `covtype.npz` |
| `--n-samples` | số nguyên | `1000000` | Tổng số mẫu khi `--dataset synthetic` |
| `--n-features` | số nguyên | `32` | Số đặc trưng khi `--dataset synthetic` |
| `--n-classes` | số nguyên | `8` | Số lớp phân loại khi `--dataset synthetic` |
| `--n-trees` | số nguyên | `64` | Tổng số cây trong rừng |
| `--max-depth` | số nguyên | `12` | Độ sâu tối đa của cây |
| `--depth-profile` | `uniform`, `heterogeneous` | `uniform` | Phân bố độ sâu đồng nhất hoặc lệch đuôi nặng |
| `--min-samples-split` | số nguyên | `10` | Số mẫu tối thiểu để xét tách nút |
| `--min-samples-leaf` | số nguyên | `5` | Số mẫu tối thiểu ở nút lá |
| `--max-features` | số nguyên (`0` = $\lfloor\sqrt{D}\rfloor$) | `0` | Số đặc trưng ứng viên tại mỗi nút |
| `--n-bins` | `[2, 256]` | `256` | Số ngăn lượng tử hóa phân vị |
| `--sketch-size` | số nguyên | `32768` | Kích thước mẫu phác thảo ước lượng phân vị |
| `--numba-threads` | số nguyên | `1` | Số luồng `Numba` trên mỗi tiến trình MPI |
| `--data-mode` | `bcast`, `shm` | `shm` | Cách phân phối dữ liệu cho nhóm `model_*` |
| `--chunk-size` | số nguyên | `1` | Kích thước lô cây cho `model_rma` và `model_mw` |
| `--batch-size` | số nguyên | `16` | Số cây mỗi lô cho `data_allreduce` và `hybrid_2d` |
| `--max-frontier` | số nguyên | `256` | Số nút tối đa mỗi lượt `MPI.Allreduce` |
| `--p-ens` | số nguyên | `2` | Số hàng song song cây trong `hybrid_2d` |
| `--p-data` | số nguyên | `2` | Số cột song song dữ liệu trong `hybrid_2d` |
| `--seed` | số nguyên | `42` | Hạt giống gốc bảo đảm tái lập tất định |
| `--output-json` | đường dẫn tệp | `""` | Đường dẫn lưu kết quả JSON (tùy chọn) |

### Ví dụ lệnh chạy cho 5 chế độ `--arch`

> Trên Windows, thay `mpiexec` bằng `"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe"`.

```bash
# 1. model_static: Chia tĩnh cây + MPI-3 Shared Memory (8 ranks x 1 thread) trên Covertype
mpiexec -n 8 python src/rf_engine.py \
    --arch model_static --dataset covtype --n-trees 64 --max-depth 14 \
    --n-bins 256 --data-mode shm --numba-threads 1

# 2. model_rma: Lock-Free MPI-3 RMA Fetch_and_op (8 ranks cùng tính, độ sâu lệch)
mpiexec -n 8 python src/rf_engine.py \
    --arch model_rma --dataset covtype --n-trees 64 --max-depth 14 \
    --depth-profile heterogeneous --n-bins 256 --data-mode shm --chunk-size 1

# 3. model_mw: Master-Worker hai chiều (Rank 0 điều phối, 7 worker tính toán)
mpiexec -n 8 python src/rf_engine.py \
    --arch model_mw --dataset covtype --n-trees 64 --max-depth 14 \
    --depth-profile heterogeneous --n-bins 256 --data-mode shm --chunk-size 1

# 4. data_allreduce: Chia ngang dữ liệu + lượng tử hóa Alltoallv + Batched Allreduce (1M mẫu)
mpiexec -n 8 python src/rf_engine.py \
    --arch data_allreduce --dataset synthetic --n-samples 1000000 --n-features 32 --n-classes 8 \
    --n-trees 64 --max-depth 12 --n-bins 64 --batch-size 16 --max-frontier 256

# 5. hybrid_2d: Lưới 2D (P_ens=4 x P_data=2 = 8 MPI ranks, mỗi rank 1 thread)
mpiexec -n 8 python src/rf_engine.py \
    --arch hybrid_2d --p-ens 4 --p-data 2 --numba-threads 1 \
    --dataset synthetic --n-samples 1000000 --n-features 32 --n-classes 8 \
    --n-trees 64 --max-depth 12 --n-bins 64 --batch-size 16 --output-json results/sample_h2d.json
```

## Chạy toàn bộ bộ Benchmark và vẽ biểu đồ

Bộ thực nghiệm `src/run_benchmarks.py` thực thi tự động đầy đủ 6 nhóm thực nghiệm (`Exp 1a` Kernel Ablation, `Exp 1b` đối sánh `scikit-learn` & $B=64/256$, `Exp 2` Strong Scaling $P=1..16$, `Exp 3` Weak Scaling lên tới $2\text{M}$ mẫu, `Exp 4` Ma trận lai 2D & Oversubscription, `Exp 5` So sánh lập lịch RMA/Static/MW, `Exp 6` Bộ nhớ USS/RSS & Binning phân tán) và lưu checkpoint vào `results/benchmark_results.json`:

```bash
python src/run_benchmarks.py
python src/plot_figures.py
```

## Biên dịch báo cáo và slide LaTeX sang PDF

### Biên dịch báo cáo (`pdflatex`, chạy 2 lượt để cập nhật mục lục và tham chiếu chéo)

```bash
cd bao_cao
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

### Biên dịch slide thuyết trình (`xelatex`, chạy 2 lượt)

```bash
cd slide
xelatex -interaction=nonstopmode presentation.tex
xelatex -interaction=nonstopmode presentation.tex
```
