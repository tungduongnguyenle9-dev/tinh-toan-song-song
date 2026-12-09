# `flows.md` — Luồng Nội Dung 22 Slide Thuyết Trình (`2D-HistRF`)

Tài liệu này khóa chặt **luồng logic, vai trò và nội dung cốt lõi** của từng slide trong bộ thuyết trình **22 trang** cho đồ án **Song song hóa huấn luyện Random Forest cho bài toán phân loại quy mô lớn bằng Python (`mpi4py` và `Numba`) — 2D-HistRF**.

> *Lưu ý:* Tệp này chỉ quy định **mạch nội dung & vai trò từng slide**; toàn bộ quy chuẩn trình bày, bố cục, kiểu chữ và màu sắc tuân thủ tuyệt đối [rules.md](rules.md).

---

## Tổng quan Luồng Logic (SCQA $\to$ Kiến trúc 2 Tầng $\to$ 4 Thực nghiệm $\to$ Khuyến nghị)
- **Phần 1 (Slide 1–6):** Bìa + Mở đầu theo khung **SCQA** (`S1` Bài toán $\to$ `S2` Ba cách tiếp cận hiện có $\to$ `C` Điểm nghẽn $\to$ `Q` Câu hỏi $\to$ `A` Câu trả lời).
- **Phần 2 (Slide 7–9):** Đi sâu **Tầng 1 — Tối ưu lõi đơn nút (`Numba` & Cache)**.
- **Phần 3 (Slide 10–13):** Đi sâu **Tầng 2 — Kiến trúc phân tán `MPI 2D` & Bảo toàn tính đúng đắn**.
- **Phần 4 (Slide 14–19):** **4 Thước đo TTSS**, thiết lập đo và **4 Thực nghiệm trọng tâm (`Exp 1–4`)**.
- **Phần 5 (Slide 20–22):** **Khuyến nghị thực chiến**, hạn chế & hướng phát triển, Cảm ơn.

---

## Phần 1: Mở đầu SCQA (Slide 1–6)

### Slide 1 — Trang bìa
- **Vai trò:** Giới thiệu đề tài, học phần, nhóm thực hiện và giảng viên hướng dẫn.
- **Nội dung:**
  - Tiêu đề: Song song hóa huấn luyện Random Forest cho bài toán phân loại quy mô lớn bằng Python (`mpi4py` và `Numba`).
  - Học phần: Tính toán song song (TTSS) — Khoa Toán - Cơ - Tin học, Trường ĐHKHTN – ĐHQGHN.
  - Nhóm sinh viên thực hiện: Nguyễn Hữu Quyết (23001554), Nguyễn Lê Tùng Dương (23001512), Đặng Phương Nam (23001539) — Lớp K68A5 Khoa học dữ liệu.
  - Giảng viên hướng dẫn: TS. Mạc Đăng Trường.

### Slide 2 — `S1` (Situation 1: Bối cảnh bài toán)
- **Vai trò:** Đặt bối cảnh ứng dụng thực tế và lý do Random Forest là bài toán giàu tiềm năng song song.
- **Nội dung:**
  - Random Forest là mô hình phân loại dữ liệu dạng bảng chủ lực nhờ độ chính xác cao và ổn định với nhiễu (điển hình: tập UCI Forest Covertype `581 012` mẫu, bài toán triệu mẫu).
  - Các cây quyết định học độc lập và kết hợp bằng bỏ phiếu mềm (*Soft Voting*), tạo tiềm năng song song tự nhiên rất lớn.
  - Khi quy mô dữ liệu tăng lên hàng trăm nghìn đến hàng triệu dòng, huấn luyện tuần tự trở nên quá chậm cho nhu cầu thực tế.

### Slide 3 — `S2` (Situation 2: Ba cách tiếp cận hiện có)
- **Vai trò:** Cung cấp ngữ cảnh đầy đủ về 3 hướng huấn luyện RF đang phổ biến trước khi phân tích điểm nghẽn ở Slide 4.
- **Nội dung:**
  1. **Đa luồng trên một máy (`scikit-learn` / Cython):** Một máy đơn giữ toàn bộ dữ liệu trong RAM, nhiều luồng chia nhau xây cây bằng CART sắp xếp chính xác.
  2. **Song song 1D theo cây (`Model-Parallel`):** Phát tán toàn bộ dữ liệu tới mọi tiến trình (`Bcast`); mỗi tiến trình tự xây độc lập $M/P$ cây (chia tĩnh hoặc Master–Worker), không giao tiếp lúc học.
  3. **Song song 1D theo dữ liệu (`Data-Parallel`):** Cắt ngang dữ liệu thành $P$ lát rời nhau ($N/P$ mẫu/rank); cả $P$ tiến trình cùng xây chung từng cây theo tầng qua `MPI.Allreduce`.

### Slide 4 — `C` (Complication: Điểm nghẽn của ba phương thức hiện có)
- **Vai trò:** Chỉ rõ bản chất khó khăn cốt lõi tương ứng 1-đối-1 với từng phương thức vừa giới thiệu ở Slide 3 (chưa gắn số liệu thực đo hay tập dữ liệu benchmark).
- **Nội dung:**
  1. **Đa luồng trên một máy (`scikit-learn` / Cython):** Thuật toán CART phải sắp xếp lại số thực tại từng nút nên chậm khi dữ liệu lớn; toàn bộ dữ liệu bị bó chặt trong RAM một máy, không mở rộng được ra nhiều nút tính toán.
  2. **Song song 1D theo cây (`Model-Parallel`):** Phát tán toàn bộ dữ liệu làm nhân bản RAM theo số tiến trình $O(P)$; cơ chế chia tĩnh dễ lệch tải khi độ sâu cây không đều, còn Master–Worker bỏ phí năng lực tính toán của Rank 0.
  3. **Song song 1D theo dữ liệu (`Data-Parallel`):** Khi cây phát triển xuống tầng sâu, số nút cần đồng bộ tăng nhanh trong khi mẫu cục bộ thu hẹp, khiến chi phí truyền thông tập thể `Allreduce` qua toàn bộ $P$ tiến trình áp đảo thời gian tính toán.

### Slide 5 — `Q` (Question: Câu hỏi trung tâm)
- **Vai trò:** Khóa bài toán thiết kế bằng đúng một câu hỏi tổng quát nhất, tạo nhịp dừng trực quan trước khi công bố kiến trúc đề xuất ở Slide 6.
- **Nội dung:**
  - Một câu hỏi trung tâm duy nhất: *Làm sao cân bằng tốc độ, bộ nhớ và truyền thông khi song song hóa Random Forest trên quy mô lớn?*

### Slide 6 — `A` (Answer: Câu trả lời — Tổng quan 2D-HistRF)
- **Vai trò:** Công bố ngay kiến trúc đề xuất 2 tầng (`2D-HistRF`) và 3 kết quả định lượng nổi bật nhất (theo nguyên lý Kim tự tháp).
- **Nội dung:**
  - Kiến trúc 2 tầng hợp nhất: **Tầng dưới** tối ưu lõi đơn nút bằng `Numba` Histogram `uint8`, `Weighted Poisson(1)` và CSR `Cache-Blocked`; **Tầng trên** tổ chức lưới tiến trình 2 chiều $P_{\text{ens}} \times P_{\text{data}}$ kết hợp điều phối không khóa `MPI-3 RMA`.
  - Ba kết quả cốt lõi:
    - **`15,83×`** nhanh hơn `scikit-learn` (8 nhân, Synthetic 1M; **`6,73×–7,71×`** trên Covertype).
    - **`5–6×`** cắt giảm thời gian chờ `Allreduce` nhờ lưới lai 2D so với Data-Parallel 1D.
    - **`LIF 1,07`** cân bằng tải động không khóa (kéo xuống từ `1,42` của chia tĩnh).

---

## Phần 2: Tầng 1 — Tối ưu Lõi Đơn Nút `Numba` & Cache (Slide 7–10)

### Slide 7 — Cơ chế `Numba LLVM`: Biên dịch mã máy & Đa luồng nội nút
- **Vai trò:** Giải thích trực tiếp vai trò của `Numba` (1 trong 2 công nghệ lõi của đề tài) trước khi đi vào các tối ưu dữ liệu và bộ nhớ đệm.
- **Nội dung:**
  - `@njit(nogil=True, cache=True)`: biên dịch toàn bộ vòng lặp đếm biểu đồ, tìm ngưỡng Gini và duyệt cây từ Python sang mã máy LLVM ngang tốc độ C.
  - Đa luồng nội nút `prange`: chia sẻ chung 1 bản dữ liệu `X_binned` trong RAM trên cùng nút tính toán, không nhân bản bộ nhớ như đa tiến trình MPI.
  - Tiền cấp phát bộ đệm làm việc & chạy `JIT Warmup` trước lúc đo để tách chi phí biên dịch khỏi thời gian thực thi.

### Slide 8 — Rời rạc hóa `uint8` & Lấy mẫu `Weighted Poisson(1)`
- **Vai trò:** Giải thích cách nén dữ liệu và cắt giảm khối lượng tính toán ngay từ bước tiền xử lý và nút gốc.
- **Nội dung:**
  - Lượng tử hóa phân vị từ `float32` (4 byte) sang `uint8` (1 byte, tối đa $B = 256$ ngăn): giảm **$4\times$ dung lượng RAM** và thay bước sắp xếp tại nút bằng đếm tần suất tuyến tính.
  - Lấy mẫu `Weighted Poisson(1)`: loại bỏ ngay **`36,8%`** mẫu có trọng số $w = 0$ tại gốc; trọng số sinh tất định theo chỉ số dòng toàn cục `gid` nên mọi tiến trình tự tính khớp nhau không cần truyền mảng chỉ số qua mạng.

### Slide 8 — Tối ưu Cache khi huấn luyện (`Feature-Major`, `eff_bins`, Trừ biểu đồ)
- **Vai trò:** Làm rõ 3 kỹ thuật mức thấp giúp lõi đơn nhân tăng tốc gần gấp đôi và tận dụng đặc thù dữ liệu.
- **Nội dung:**
  - Bố cục `Feature-Major` `(D, N)` kèm đồng phân hoạch Hoare `(idx, w_arr, y_perm)` giúp CPU đọc tuần tự trúng *cache line*, tăng tốc lõi đơn nhân **`1,91×`**.
  - Ghi nhận số ngăn thực tế `eff_bins[f]`: rút vòng quét từ `256` xuống **`2` ngăn** trên `44` cột nhị phân của Covertype (nhẹ hơn **`128×`**) và bỏ qua cột hằng số.
  - Phép trừ biểu đồ (*Histogram Subtraction*: `Con lớn = Cha − Con nhỏ`): chỉ đếm nút con nhỏ, tăng tốc **`2,47×`** ở chế độ cố định đặc trưng theo cây (`bytree`); giải thích ngắn gọn vì sao không trừ trực tiếp được ở `bynode`.

### Slide 9 — Nén rừng `CSR` & Suy luận `Cache-Blocked`
- **Vai trò:** Giải quyết nút cổ chai *cache miss* ở giai đoạn suy luận (dự đoán).
- **Nội dung:**
  - Nén bỏ toàn bộ nút rỗng thành 6 mảng phẳng `CSR` (`13 + 4K` byte/nút), thu gọn dung lượng rừng **`17,54×`** (`82,0 MB → 4,67 MB`) để từng cây nằm gọn trong L1/L2 cache.
  - Đảo thứ tự duyệt sang khối **`512` mẫu** với cây ở vòng ngoài (*Tree-Outer*), giữ từng cây nóng trong cache cho cả 512 mẫu $\to$ tăng tốc suy luận **`2,50×`** (`2,46s → 0,985s`).

---

## Phần 3: Tầng 2 — Kiến trúc Phân Tán `MPI 2D` & Tính Đúng Đắn (Slide 10–13)

### Slide 10 — Kiến trúc lưới tiến trình hai chiều ($P_{\text{ens}} \times P_{\text{data}}$)
- **Vai trò:** Trình bày thiết kế trung tâm hợp nhất cả 3 mô hình song song trong cùng một khung lập trình.
- **Nội dung:**
  - Dùng `comm.Split` tách `MPI.COMM_WORLD` thành 2 bộ giao tiếp trực giao: hàng ngang `data_comm` ($P_{\text{data}}$ rank, giữ $1/P_{\text{data}}$ dữ liệu, đồng bộ `Allreduce`) và cột dọc `ens_comm` ($P_{\text{ens}}$ rank, giữ cùng lát dữ liệu, xây các nhóm cây độc lập, gộp xác suất `Reduce` lúc suy luận).
  - Ba trường hợp đặc biệt của cùng một lưới: $P_{\text{data}} = 1$ (Model-Parallel), $P_{\text{ens}} = 1$ (Data-Parallel), và $P_{\text{ens}}, P_{\text{data}} > 1$ (2D-Hybrid).

### Slide 11 — Đối chiếu 3 mô hình song song hóa
- **Vai trò:** So sánh trực diện ưu/nhược điểm của từng mô hình để làm rõ vai trò dung hòa của lưới 2D.
- **Nội dung:**
  - Đối chiếu `Model-Parallel (P×1)`, `Data-Parallel (1×P)` và `2D-Hybrid (P_ens×P_data)` trên 4 tiêu chí: bộ nhớ dữ liệu/rank, lưu lượng truyền thông khi học, cân bằng tải và kịch bản áp dụng.
  - Nhấn mạnh: lưới 2D cắt nhỏ RAM theo $P_{\text{data}}$ đồng thời giảm lưu lượng `Allreduce` đi **$P_{\text{ens}}$ lần** so với Data-Parallel 1D.

### Slide 12 — Cân bằng tải động không khóa `MPI-3 RMA`
- **Vai trò:** Giải thích cơ chế điều phối cây vượt qua cả chia tĩnh và Master–Worker khi cây có độ sâu lệch nhau.
- **Nội dung:**
  - `model_static`: không tốn chi phí điều phối nhưng mất cân bằng nặng khi cây sâu/nông lệch nhau ($\mathrm{LIF} = 1{,}42$).
  - `model_mw` (Master–Worker): cân bằng động tốt nhưng lãng phí hoàn toàn năng lực tính toán của Rank 0 ($1/P$ CPU).
  - `model_rma` (**Lock-Free MPI-3 RMA**): dùng cửa sổ nguyên tử **8 byte** (`Fetch_and_op`), cho phép **100% tiến trình (bao gồm Rank 0)** tự kéo lô cây mới, giữ $\mathrm{LIF} \approx 1{,}07$.

### Slide 13 — Đồng bộ `Batched Allreduce` & Bảo toàn khớp từng bit (`Bit-Exact MD5`)
- **Vai trò:** Trình bày cơ chế giảm độ trễ mạng trong Data/Hybrid-Parallel và chứng minh tính đúng đắn tuyệt đối của hệ thống song song.
- **Nội dung:**
  - Gom lô $B_{\text{tree}} = 16$ cây theo từng tầng, lọc nút dừng cục bộ không qua mạng, nén bộ đệm phẳng `int32` theo `eff_bins[f]` và đồng bộ 1 lần qua `data_comm.Allreduce(SUM)` (zero-copy).
  - Ba cơ chế bảo toàn **Bit-Exact MD5** xuyên suốt DFS và BFS: định danh `gid` + Heap `cid`, đếm nguyên `int32` + ngưỡng `1e-12` + `round(..., 11)`, đã xác minh **5/5 ca kiểm thử `pytest`**.

---

## Phần 4: Thước Đo TTSS & 4 Thực Nghiệm Trọng Tâm (Slide 14–19)

### Slide 14 — Bốn thước đo Tính toán song song (tối giản công thức)
- **Vai trò:** Thiết lập hệ quy chiếu lý thuyết môn TTSS trước khi đọc biểu đồ thực nghiệm (diễn đạt trực quan, không đặt công thức phức tạp).
- **Nội dung:**
  - **Định luật Amdahl (Strong Scaling):** Phần tuần tự và nghẽn phần cứng chặn trần mức tăng tốc khi tăng $P$.
  - **Mô hình mạng Hockney:** Chi phí gửi tin phụ thuộc độ trễ khởi tạo và lượng dữ liệu — cần gom lô và thu nhỏ thông điệp.
  - **Hệ số lệch tải ($\mathrm{LIF}$):** Chênh lệch giữa máy chạy lâu nhất và mức trung bình; càng gần `1,0` càng ít thời gian chờ rào chắn.
  - **Quá tải luồng (*Oversubscription*):** Tổng luồng thực thi không nên vượt số luồng phần cứng ($P \cdot T \le 16$).

### Slide 15 — Cấu hình phần cứng & Hai thái cực dữ liệu
- **Vai trò:** Nêu rõ điều kiện đo đạc trung thực và lý do chọn 2 bộ dữ liệu kiểm thử đối lập nhau.
- **Nội dung:**
  - Phần cứng & môi trường: Intel Core i9-9880H (**8 nhân vật lý / 16 luồng logic**), 32 GB RAM, `Open MPI 5.0.11`, `Numba 0.68.1`, `scikit-learn 1.9.1`; làm ấm JIT trước bấm giờ, ghim luồng BLAS/OMP, lặp lẻ lấy **trung vị**.
  - Hai bộ dữ liệu: **UCI Covertype (`581 012` mẫu, $D=54$, $K=7$)** có `44` cột nhị phân (thử nén `eff_bins=2`) vs **Synthetic (`1 000 000` mẫu, $D=32$, $K=8$)** toàn cột liên tục dày (thử băng thông RAM & `Allreduce`).

### Slide 16 — `EXP 1`: Tách lớp lõi & Đối sánh với `scikit-learn`
- **Vai trò:** Chứng minh hiệu năng thực tế vượt trội so với thư viện chuẩn công nghiệp và đánh giá minh bạch sự đánh đổi độ chính xác.
- **Nội dung:**
  - Trên Covertype: nhanh hơn `sklearn n_jobs=8` từ **`6,73×`** (`B=256`, `3,72s`) đến **`7,71×`** (`B=64`, `3,25s` vs `25,02s`); suy luận `Hybrid 4×2` nhanh hơn **`2,09×`**.
  - Trên Synthetic 1M: nhanh hơn `sklearn n_jobs=8` tới **`15,83×`** (`7,54s` vs `119,37s`), độ chính xác gần như tương đương (`0,9492` vs `0,9501`).
  - Đánh đổi minh bạch: trên Covertype độ chính xác giảm ~`3,36%` (`0,7735` vs `0,8071`) do lượng tử hóa `256` ngăn phân vị.

### Slide 17 — `EXP 2`: Mở rộng mạnh 3 mô hình (Strong Scaling — Amdahl & Hockney)
- **Vai trò:** Đối chứng khả năng mở rộng và chi phí truyền thông `Allreduce` của 3 mô hình từ $P = 1 \to 16$.
- **Nội dung:**
  - `model_rma` mở rộng tốt nhất: đạt **`7,23×`** (Covertype, $P=16$) và **`4,59×`** (Synthetic 1M, $P=12$) vì không trao đổi histogram.
  - `data_allreduce` nghẽn nặng trên Synthetic 1M dày đặc: thời gian `Allreduce` chiếm tới **`60,3%`** ở $P=16$, kéo tốc độ về `1,06×` (khớp mô hình Hockney).
  - `hybrid_2d (4×2)` giảm thời gian chờ `Allreduce` **`5,0×–6,0×`**, nhanh gần gấp đôi Data-Parallel 1D; toàn bộ 30 lượt chạy khớp 100% MD5.

### Slide 18 — `EXP 3`: Ma trận lưới 2D $P_{\text{ens}} \times P_{\text{data}} \times T$ & Quá tải luồng
- **Vai trò:** Tìm điểm cân bằng tối ưu giữa tốc độ và bộ nhớ RAM (USS) khi kết hợp MPI + đa luồng `Numba`, và chứng minh tác hại của *Oversubscription*.
- **Nội dung:**
  - Khảo sát 19 cấu hình trên Synthetic 1M (tất cả cùng mã MD5): `Pure Numba 1×1×8` tốn ít RAM nhất (`222 MB`, `5,61×`).
  - Cấu hình lai **Hybrid 1D `2×1×4`** (`340 MB`, `5,36×`) chạy ngang Pure MPI `8×1×1` (`1 273 MB`, `5,34×`) nhưng tiết kiệm tới **`3,74×` RAM**.
  - Khi mở quá 16 luồng phần cứng ($W = 32, 64$), hiệu suất mỗi luồng sụp đổ chỉ còn **`9,6%`** ở `8×1×8 (64w)` trong khi RAM tăng `5,8×`.

### Slide 19 — `EXP 4`: Cân bằng tải `MPI-3 RMA` trên cây lệch độ sâu
- **Vai trò:** Chứng minh định lượng ưu thế của lập lịch động một phía không khóa so với chia tĩnh và Master–Worker.
- **Nội dung:**
  - Trên phân bố cây đồng nhất (*uniform*): `model_mw` chậm hơn `22%` ở $P=4$ do mất Rank 0, còn `model_rma` ngang hoặc nhanh hơn `model_static`.
  - Trên phân bố cây lệch độ sâu (*heterogeneous*): `model_static` đẩy $\mathrm{LIF}$ lên **`1,2279`** ($P=4$) và **`1,4235`** ($P=8$); `model_rma` kéo $\mathrm{LIF}$ xuống còn **`1,0288`** ($P=4$) và **`1,0750`** ($P=8$), nhanh hơn Static **`1,44×`** và nhanh hơn Master–Worker **`1,20×–1,49×`**.

---

## Phần 5: Kết Luận, Khuyến Nghị & Cảm Ơn (Slide 20–22)

### Slide 20 — Khuyến nghị chọn cấu hình thực chiến
- **Vai trò:** Chuyển hóa toàn bộ kết quả thực nghiệm thành quy tắc ra quyết định rõ ràng cho người dùng hệ thống.
- **Nội dung:**
  - Dữ liệu vừa RAM 1 máy & cây lệch độ sâu $\to$ chọn **`model_rma`** (tốc độ tối đa, cân bằng tải động).
  - Cần vừa nhanh vừa tiết kiệm RAM trên 1 nút đa nhân $\to$ chọn **Hybrid 1D `2×1×4`** (giảm `3,74×` RAM).
  - Dữ liệu vượt RAM 1 máy (phân mảnh ngang) $\to$ chọn **Lưới lai `hybrid_2d`** (giảm `5–6×` truyền thông `Allreduce`), và luôn giữ tổng luồng $P \cdot T \le N_{\text{logical}}$.

### Slide 21 — Hạn chế đã nhận diện & Hướng phát triển
- **Vai trò:** Đánh giá khách quan các giới hạn kỹ thuật thực tế và định hướng mở rộng kiến trúc trong tương lai.
- **Nội dung:**
  - **Ba hạn chế hiện hữu:** Nghẽn `Allreduce` tầng sâu trên dữ liệu liên tục dày; cạnh tranh băng thông RAM trên một nút đơn; sai số lượng tử hóa `256` ngăn trên đặc trưng đa đỉnh (Covertype).
  - **Ba hướng mở rộng:** Triển khai trên cụm đa nút liên kết InfiniBand/RoCE; chuyển đổi gom cây con cục bộ ở tầng sâu (*Hybrid Subtree Gathering*); tăng tốc pha dựng biểu đồ trên GPU (`Numba CUDA` + NCCL).

### Slide 22 — Slide Cảm ơn
- **Vai trò:** Kết thúc bài thuyết trình gọn gàng và mở phần hỏi đáp.
- **Nội dung:** Lời cảm ơn giảng viên và lớp đã lắng nghe; tên nhóm thực hiện.
