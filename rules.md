# Quy tắc Thiết kế & Soạn thảo Slide — 2D-HistRF (`rules.md`)

Tài liệu này quy định các nguyên tắc bắt buộc khi xây dựng bộ slide thuyết trình cho đồ án **Song song hóa huấn luyện Random Forest cho bài toán phân loại quy mô lớn bằng Python (`mpi4py` và `Numba`) — 2D-HistRF**, theo phong cách tư vấn / học thuật tối giản (tham chiếu phong cách Oliver Wyman). Mọi slide phải tuân thủ chặt chẽ các tiêu chí dưới đây.

---

## 1. Công nghệ & Định dạng
- **Định dạng:** Slide được viết bằng **HTML** (HTML/CSS/JS thuần hoặc template trình chiếu HTML tĩnh, tỷ lệ **16:9**, hỗ trợ chuyển slide bằng bàn phím).
- **Tính độc lập:** Mở trực tiếp trên trình duyệt là trình chiếu được ngay, hiển thị ổn định trên máy chiếu.
- **Phạm vi nội dung bám sát báo cáo:** Chỉ trình bày đúng **4 thực nghiệm trọng tâm** đã chốt trong báo cáo (`Exp 1: Ablation & vs scikit-learn`, `Exp 2: Strong Scaling 3 mô hình`, `Exp 3: Ma trận 2D & Quá tải luồng`, `Exp 4: Cân bằng tải MPI-3 RMA`), nhúng trực tiếp các biểu đồ 300 DPI từ `bao_cao/images/`.

---

## 2. Nguyên tắc Truyền đạt Nội dung
- **Ưu tiên hiểu nhanh:** Câu từ **đơn giản, ngắn gọn, dễ hiểu** — giảng viên và người xem đọc lướt trong 5–10 giây là nắm được ý chính, ưu tiên trọng tâm môn **Tính toán song song (TTSS)**.
- **Quy tắc viết Tiêu đề (phân tích từ mẫu chuẩn `slide/reference/oliver_wyman_reference.pdf` — KHÔNG học phần sub-title):**
  - Mỗi slide chỉ có **1 tiêu đề chính** viết hoa toàn bộ (**ALL CAPS**), đậm, căn trái góc trên; **tuyệt đối không dùng dòng phụ đề (sub-title)** bên dưới.
  - **Giữ nhịp điệu xen kẽ 4 dạng tiêu đề tự nhiên** (tỷ lệ thực tế trên 22 trang nội dung của mẫu Oliver Wyman):
    1. *Cụm danh từ siêu ngắn 1 dòng (~36%, chữ đen toàn bộ):* Gọi thẳng chủ đề/góc nhìn trong 3–7 từ, không nhồi con số kiểu quảng cáo (ví dụ: `BỐI CẢNH: RANDOM FOREST TRÊN DỮ LIỆU TRIỆU MẪU`, `BA MÔ HÌNH SONG SONG HÓA RANDOM FOREST`).
    2. *Câu nhận định động từ mạnh (~36%, chữ đen toàn bộ, 1–2 dòng):* Một câu hoàn chỉnh nêu bản chất sự khác biệt hoặc kết quả, **không ép mọi câu đều phải nhồi con số** (ví dụ: `PYTHON THUẦN VÀ SONG SONG 1D ĐỀU ĐỤNG TRẦN Ở QUY MÔ LỚN`, `HIỆU NĂNG PHÂN HÓA RÕ RỆT GIỮA BA MÔ HÌNH SONG SONG`).
    3. *Câu hỏi trực diện 1 dòng (~10%, chữ đen toàn bộ):* Ngắn gọn 7–10 từ để mở bài toán hoặc dẫn vào so sánh (ví dụ: `LÀM SAO CÂN BẰNG TỐC ĐỘ, BỘ NHỚ VÀ TRUYỀN THÔNG?`, `VÌ SAO MPI-3 RMA VƯỢT TRỘI STATIC VÀ MASTER–WORKER?`).
    4. *Nhãn màu chủ đạo trước dấu hai chấm (~18%, rất tiết chế — tối đa ~4/21 slide):* Dùng dạng `<NHÃN #0F4C5C>: <NỘI DUNG ĐEN>` chỉ để chốt câu trả lời trọng tâm hoặc đánh dấu một cụm slide chung phạm vi (ví dụ: `2D-HISTRF: KẾT HỢP LÕI NUMBA HISTOGRAM VÀ LƯỚI HAI CHIỀU`, hoặc cụm `EXP 1:`–`EXP 4:`).
  - **Không kéo dài mọi tiêu đề thành câu 14–16 từ:** Ưu tiên tối đa **1 dòng gọn sắc** cho cụm danh từ và câu hỏi; chỉ sang dòng 2 khi là câu nhận định đầy đủ ý.
- **Tách slide khỏi lời nói & Không đưa biến/hàm code lên slide:** Slide chỉ giữ khung ý cốt lõi về **lý thuyết chung và phương pháp luận**. Tuyệt đối không đưa tên biến, tên hàm, câu lệnh hoặc đường dẫn mã nguồn (như `comm.Split`, `ens_comm`, `eff_bins[f]`, `@njit`, `src/...`) lên nội dung slide; mọi chi tiết cài đặt cụ thể chỉ trình bày bằng miệng khi được hỏi.
- **Nhấn từ khóa bằng in đậm nội tuyến (*Inline Bold Scanning*):** Không tô nhiều màu chữ trong cùng một đoạn; chỉ **in đậm 3–5 từ khóa hoặc con số đắt nhất** trong mỗi ý để mắt người đọc quét nhanh.
- **Không dùng thẻ hay câu chốt thừa:** **Không sử dụng thẻ (badge/tag trang trí thừa) hoặc khung/câu chốt (takeaway box, callout banner) ở cuối slide.**

---

## 3. Mật độ Text, Bố cục & Ưu tiên Trực quan
- **Giới hạn mật độ text:** Phần chữ **không chiếm quá 50% diện tích slide**, luôn giữ khoảng trắng (*whitespace*) thoáng mắt.
  - *Ngoại lệ:* Với slide công thức lý thuyết HPC (Amdahl, Hockney, LIF), vẫn phải chắt lọc tối đa và chia bố cục gọn gàng.
- **Sơ đồ & biểu đồ hơn văn bản:** Nội dung nào diễn đạt được bằng **sơ đồ lưới 2D, luồng Batched Allreduce, cấu trúc CSR, biểu đồ 300 DPI hoặc bảng đối chiếu** thì luôn ưu tiên dùng thay cho gạch đầu dòng text.
- **Phong cách phẳng, tối giản (*Flat & Hairline Dividers*):**
  - Nền trắng tuyệt đối (`#FFFFFF`), **không dùng khung bo góc hay đổ bóng (no card shadows)**.
  - Phân tách khu vực và bảng bằng **đường kẻ ngang mảnh 1px** (bảng không kẻ dọc thừa).
- **4 mẫu bố cục ưu tiên (thay cho bullet truyền thống):**
  1. **Cột đánh số lớn (`1 | 2 | 3 | 4`) + thanh tiêu đề màu chủ đạo** (cho liệt kê điểm nghẽn tuần tự, kỹ thuật tối ưu lõi Numba, đóng góp & hạn chế).
  2. **Hàng ngang có icon tròn đặc bên trái + đường kẻ ngang mảnh** (cho trình bày cơ chế kỹ thuật: `MPI-3 RMA`, `Bit-Exact MD5`, xử lý sự cố `Open MPI`).
  3. **Ma trận ô màu so sánh** (cho đối chiếu `Model-Parallel` vs `Data-Parallel` vs `2D-Hybrid`, hoặc `Static` vs `Master–Worker` vs `MPI-3 RMA`).
  4. **Thanh mũi tên Chevron bên trái + giải thích bên phải** (cho quy trình thực thi 5 giai đoạn hoặc tiêu chí lựa chọn kiến trúc).
  - *Với 4 slide Thực nghiệm:* Dùng bố cục **Biểu đồ 300 DPI bên trái (~62–65%) + 1 con số nổi bật & 2–3 nhận xét HPC ngắn bên phải (~35%)**.

---

## 4. Màu sắc (Tối giản & Đồng bộ với Báo cáo)
- **Không màu mè:** Tránh phối nhiều màu, tránh gradient sặc sỡ hoặc hiệu ứng rối mắt.
- **Hệ màu cố định (đồng bộ hoàn toàn với báo cáo `bao_cao/main.pdf` và 4 biểu đồ PNG):**
  - **Nền:** Trắng `#FFFFFF` (nền phụ xám rất nhạt `#F4F5F7` khi cần tách vùng nhẹ).
  - **Chữ:** Đen/than `#111111` có độ tương phản cao.
  - **Màu chủ đạo (Primary):** Xanh cổ vịt đậm `#0F4C5C` dùng cho nhãn tiêu đề, thanh tiêu đề cột, số thứ tự lớn, icon tròn, ô ma trận.
  - **Màu nhấn tiết chế (Accent):** Chỉ dùng hổ phách `#D97706` cho con số hiệu năng nổi bật, hoặc đỏ trầm `#B91C1C` khi cần đánh dấu nút cổ chai / lỗi quá tải luồng.

---

## 5. Kiểu chữ (Typography)
- **Cặp font tương phản chuẩn doanh nghiệp** (hỗ trợ đầy đủ dấu tiếng Việt):
  - **Tiêu đề (ALL CAPS):** Font không chân dáng hẹp, đậm — **Barlow Condensed** hoặc **Oswald**.
  - **Nội dung thân:** Font sans-serif hiện đại, sạch — **Inter** hoặc **Be Vietnam Pro**.
  - **Từ khóa kỹ thuật / hàm MPI & cấu hình:** Font monospace sạch — **JetBrains Mono**.
- **Phân cấp nhất quán:** Cỡ chữ tiêu đề, tiêu đề cột, nội dung và chú thích đồng nhất xuyên suốt toàn bộ deck (cỡ chữ thân tối thiểu 18–20px ở khung 16:9 để đọc rõ trên máy chiếu).

---

## 6. Footer, Nguồn & Slide Bìa / Kết
- **Footer tối giản:** Không dùng thanh màu dày ở đáy slide. Góc trái dưới chỉ đặt tên đề tài/nhóm cỡ nhỏ (`TTSS — 2D-HistRF (mpi4py & Numba)`); góc phải dưới đặt **số trang** cỡ nhỏ.
- **Ghi chú nguồn:** Slide có trích dẫn lý thuyết hoặc số liệu đo đặt dòng `Nguồn:` cỡ rất nhỏ ngay phía trên footer (ví dụ: `Nguồn: Breiman (2001), Amdahl (1967), Hockney (1994), Hoefler et al. (2015), đo thực tế trên Intel i9-9880H (8C/16T)`).
- **Slide 1 (Bìa):** Tiêu đề ALL CAPS cỡ lớn căn trái trên nền tối/đồ họa phẳng phủ lớp mờ mượt, kèm tên học phần, danh sách 3 thành viên (Nguyễn Hữu Quyết, Nguyễn Lê Tùng Dương, Đặng Phương Nam) và GVHD TS. Mạc Đăng Trường gọn gàng.
- **Slide cuối (Cảm ơn):** Nền trắng sạch, chỉ đặt thông điệp cảm ơn và tên nhóm căn giữa, tối giản tuyệt đối.

---

## 7. Quy tắc Ghi nhận Kinh nghiệm (Agent Self-Improvement)
- **Bắt buộc cập nhật sau mỗi lần sửa lỗi / góp ý:** Mỗi khi agent phát hiện lỗi sai và tự sửa, hoặc nhận được góp ý/chỉnh sửa từ người dùng (về bố cục, câu chữ, màu sắc, sơ đồ, HTML/CSS...), agent **phải tự động đúc kết ngắn gọn bài học kinh nghiệm đó và ghi bổ sung vào mục `Nhật ký Kinh nghiệm` bên dưới** trong `rules.md` để không bao giờ lặp lại ở các slide hoặc lần chỉnh sửa sau.

---

## Nhật ký Kinh nghiệm (Lessons Learned)
- **Tránh rớt 1 từ đơn lẻ (widow word) ở thanh mô tả ngang:** Khi viết câu 1 dòng trong dải nhấn đầu slide, căn độ dài để câu nằm trọn trên đúng 1 hàng, không để rớt 1 từ sang dòng thứ hai.
- **Không để text gợi ý phím tắt (HUD hint) đè lên góc slide bìa tối:** Giữ khung hình 16:9 sạch tuyệt đối khi trình chiếu và khi chụp ảnh kiểm tra.
- **Trích dẫn nguồn hoặc lý thuyết nào phải có nội dung tương ứng trên slide:** Nếu nhắc định luật Amdahl, mô hình Hockney hay hệ số $\mathrm{LIF}$ thì phải trình bày rõ ý nghĩa và gắn trực tiếp vào biểu đồ thực nghiệm tương ứng, không nhắc thoáng qua.
- **Đồng bộ tuyệt đối các khối cùng hàng / cùng cấp:** Không tô kín nền màu đậm, không gắn viền/thanh màu chỉ cho một vài box trong cùng một hàng; mọi box đồng cấp phải dùng chung một kiểu nền (`#F4F5F7` hoặc `#FFFFFF`), cùng cấu trúc khung và cùng chữ đen `#111111`. Chỉ dùng thanh tiêu đề màu chủ đạo `#0F4C5C` khi toàn bộ cột/khối cùng nhóm dùng đồng nhất.
- **Không lặp khuôn tiêu đề `A: BCDEF` trên mọi slide:** Phần lớn tiêu đề (~80%) phải là chữ đen toàn bộ (câu kết luận, cụm danh từ hoặc câu hỏi); chỉ dùng nhãn màu trước dấu hai chấm khi đánh dấu chuỗi nhiều slide cùng cụm kỹ thuật.
- **Đảm bảo khoảng đệm (padding) cho nhãn trên mũi tên và chữ trong hộp SVG:** Luôn giữ khoảng hở tối thiểu 12–16px hai bên nhãn mũi tên, lề trong hộp SVG và tối thiểu 24px giữa đáy hộp SVG với dòng chú thích bên dưới để tuyệt đối không xảy ra đè chữ.
- **Mọi slide kỹ thuật phải gắn trực tiếp với bài toán 2D-HistRF:** Dùng trực tiếp số liệu và bối cảnh thực tế của dự án (UCI Covertype $581\,012$ mẫu, Synthetic $1$ triệu mẫu, lưới $P_{\text{ens}} \times P_{\text{data}} \times T$, `MPI-3 RMA Fetch_and_op`, `Allreduce`, `LIF`, `USS`, `Bit-Exact MD5`) thay vì ví dụ trừu tượng kiểu sách giáo khoa; chỉ dùng đúng 4 thực nghiệm trọng tâm (`Exp 1–4`) khớp với báo cáo.
- **Đặt màu chữ trắng riêng cho thẻ `strong` trên nền tối (Slide Bìa):** Vì quy tắc chung gán `strong { color: #111111 }`, luôn khai báo `.slide-cover strong { color: #ffffff }` để chữ in đậm trên bìa tối không bị chìm màu.
- **Kiểm tra rớt từ đơn lẻ (widow word) ở cả dòng chú thích KPI và mô tả cột:** Luôn chụp ảnh PNG 1280×720 kiểm tra thực tế từng slide; rút gọn ngay những dòng chỉ rớt 1 từ sang hàng mới.
- **Xen kẽ nhịp tiêu đề theo mẫu Oliver Wyman (không viết mọi slide cùng 1 kiểu câu dài):** Kết hợp tự nhiên cụm danh từ 1 dòng (3–7 từ), câu nhận định động từ mạnh, câu hỏi ngắn 1 dòng và chỉ dùng nhãn màu chủ đạo trước dấu hai chấm ở tối đa ~18% số slide; tuyệt đối không dùng dòng sub-title bên dưới tiêu đề chính.
- **Tách bạch phần đặt vấn đề khỏi số liệu thực đo:** Ở slide phân tích điểm nghẽn hiện có (Complication) trước khi giới thiệu thiết lập thực nghiệm, không đưa số liệu benchmark hay tên tập dữ liệu/phần cứng vào bảng; chỉ tập trung trình bày 1-đối-1 phương thức và khó khăn cốt lõi theo đúng thứ tự slide bối cảnh trước đó, không dùng khung/thẻ dẫn nhập.
- **Công nghệ lõi trong tên đề tài phải có slide giải thích trực tiếp cơ chế:** Không chỉ nói cấu trúc dữ liệu đi kèm mà phải dành slide làm rõ vai trò thực thi của chính công nghệ lõi theo ngôn ngữ nguyên lý, lý thuyết và phương pháp luận.
- **Không dùng tên biến và tên hàm trong code trên slide:** Mọi slide chỉ trình bày **lý thuyết chung và phương pháp luận**; không đưa tên biến, tên hàm, API code hay tên file mã nguồn lên slide (trừ tên công nghệ/giao thức chung như `MPI`, `Numba`, `Allreduce`, `RMA` ở mức khái niệm).
