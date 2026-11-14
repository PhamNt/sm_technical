# Technical & Research Review
## SmartLogistics NYC — Đánh giá kỹ thuật và hướng nghiên cứu

**Phạm vi:** Rà soát mã nguồn, cấu hình và kết quả được lưu trong dự án tại thời điểm biên soạn 12/11/2026. Đây là bản review ngắn, chưa phải báo cáo tốt nghiệp hay tổng quan tài liệu nghiên cứu đầy đủ. Nội dung giữ cấu trúc bảy phần; các dấu ngắt trang chỉ phân tách phần, số trang thực tế phụ thuộc cách dàn trang. Số liệu điều phối được đối chiếu với `final_validation`; số liệu mô hình và hiệu chỉnh giao thông được dẫn riêng từ các tệp tương ứng. Late Risk chỉ là đề xuất nghiên cứu, chưa được triển khai hay thực nghiệm trong phạm vi tài liệu này.

## 1. Bài toán: tối ưu hoạt động lấy hàng trong ngày

SmartLogistics NYC mô phỏng việc điều phối nhân viên từ một kho trung tâm đến các cửa hàng lấy hàng rồi quay về kho. Đơn xuất hiện dần trong ngày. Khi quyết định, hệ thống chỉ biết các đơn đã xuất hiện, trạng thái nhân viên và thời gian di chuyển dự báo. Câu hỏi chính là: **nên giao đơn nào cho ai, gom những đơn nào vào cùng chuyến và đi theo thứ tự nào để giảm đơn chưa lấy, giảm trễ và giảm thời gian chạy xe?**

Phạm vi hiện tại là một vùng Midtown Manhattan khoảng 3 × 3 km, với một kho, 20 cửa hàng và bốn nhân viên. Mạng đường dùng trong thực nghiệm có 555 nút và 1.068 đoạn đường có hướng, lấy từ phần liên thông mạnh lớn nhất của mạng OpenStreetMap. Cách chọn này bảo đảm các địa điểm trong mạng làm việc có thể đi đến nhau, nhưng cũng loại bỏ một phần mạng ban đầu. [S1, S2]

### 1.1. Thứ tự ưu tiên của mục tiêu

Dự án so sánh phương án bằng bộ ba **(U, L, T)** theo thứ tự ưu tiên:

| Đại lượng | Ý nghĩa trong kết quả mô phỏng |
|---|---|
| U | Số đơn đã xuất hiện nhưng chưa lấy hàng xong khi hết ngày |
| L | Tổng số giây trễ của các đơn đã lấy hàng xong |
| T | Tổng thời gian di chuyển thực thi của toàn đội đến lúc hết ngày |

Trước hết chọn phương án có U nhỏ hơn. Chỉ khi U bằng nhau mới so L; nếu L cũng bằng nhau mới so T. Vì vậy, giảm một đơn chưa lấy được ưu tiên hơn mọi mức giảm thời gian chạy xe. Đây là lựa chọn nghiệp vụ khá mạnh, cần được giải thích khi bảo vệ đồ án; dự án chưa quy đổi ba yếu tố thành tiền hay một tổng có trọng số. [S3]

**Hạn chót được đo tại thời điểm lấy hàng xong ở cửa hàng.** Một đơn được ghi nhận hoàn thành theo chỉ tiêu này vẫn có thể đang trên xe, chưa được dỡ tại kho. Các tên gọi “giao hàng đúng hạn” hoặc “đã giao xong” sẽ gây hiểu nhầm nếu dùng thay cho “lấy hàng đúng hạn”.

### 1.2. Các ràng buộc chính

Mỗi nhân viên chở tối đa 10 kiện; mỗi đơn có 1–5 kiện và không được chia nhỏ. Nhân viên chỉ bắt đầu chuyến mới khi đang rảnh, xe rỗng và ở kho. Chuyến đã nhận có thứ tự điểm dừng và danh sách đơn cố định. Phần kế hoạch chưa giao thực thi còn có thể sửa; đơn chưa xuất hiện không được đưa vào tối ưu.

Nếu đến sớm, nhân viên phải chờ hàng sẵn sàng. Thời gian lấy hàng tại một điểm dừng bằng 60 giây cộng 15 giây cho mỗi kiện; dỡ hàng tại kho bằng 120 giây cộng 5 giây cho mỗi kiện. Phương án mới phải dự báo quay về và dỡ xong trước 17:00. Khi thực thi, sai số dự báo vẫn có thể khiến chuyến chưa xong lúc 17:00; mô phỏng dừng tại đó, không tự chạy tiếp để hoàn tất hàng tồn. [S2, S3]

Đây là bài toán điều phối động có sức chứa, thời điểm sẵn sàng và hạn chót lấy hàng. Phạm vi chưa bao gồm nhiều kho, giao đến người nhận, chia đơn hay đổi nhiệm vụ giữa đường.

<div style="page-break-after: always;"></div>

## 2. Kiến trúc: từ dữ liệu đường đi đến quyết định điều phối

Luồng chính hiện tại là **Uber Movement → LightGBM dự báo tốc độ đoạn đường → A* tìm đường theo thời gian → Greedy hoặc ALNS lập chuyến → bộ máy mô phỏng thực thi**. Dữ liệu đường từ OpenStreetMap cung cấp cấu trúc mạng cho cả tìm đường và mô phỏng. [S1, S4, S5]

```text
OpenStreetMap ──→ Mạng đường có hướng ───────────────────┐
                         │                              │
Uber Movement ──→ Ghép dữ liệu tốc độ lên đoạn đường     │
                         │                              │
                         ├─→ LightGBM → Thời gian dự báo │
                         │                │             │
                         │                ↓             │
                         │            A* tìm đường      │
                         │                │             │
                         │                ↓             │
                         │       Greedy / ALNS lập chuyến
                         │                │             │
                         └─→ Hiệu chỉnh   ↓             │
                             Traffic V2 → Mô phỏng ←────┘
                                          │
                                          ↓
                               Trạng thái mới, U/L/T,
                               nhật ký và phát lại
```

Hai nhánh từ Uber dùng chung nguồn dữ liệu huấn luyện, nhưng có vai trò khác nhau. LightGBM tạo dự báo cho người lập kế hoạch. Traffic V2 tạo môi trường giao thông ngẫu nhiên để thực thi. **Traffic V2 không lấy dự báo LightGBM làm thời gian thực tế.** Tuy vậy, nó vẫn là giao thông tổng hợp được hiệu chỉnh từ dữ liệu, không phải quan sát độc lập ngoài đường. [S6]

### 2.1. Vai trò của Uber và LightGBM

Uber Movement cung cấp tốc độ trung bình theo giờ. Dự án ghép các quan sát lịch sử với đoạn đường trong mạng hiện có, rồi xây dựng 33 đầu vào mô tả vị trí, chiều dài, hướng, loại đường, kết nối và thời gian. Một mô hình LightGBM dùng chung dự báo tốc độ cho mọi đoạn có đủ đầu vào. Thời gian đoạn đường được tính bằng chiều dài chia cho tốc độ đã đổi đơn vị. [S4]

Tệp **`ml/artifacts/eta_lightgbm.txt` là mô hình dự báo thời gian cả chuyến của giai đoạn trước**, gắn với dữ liệu taxi năm 2016. Luồng tìm đường hiện tại dùng **`edge_speed_lightgbm.txt`**, huấn luyện trên Uber năm 2019. Không nên mô tả dữ liệu taxi là nguồn nhãn tốc độ từng đoạn đường hoặc nói mô hình ETA cũ đang dẫn đường cho ALNS. [S1, S4]

### 2.2. Vai trò và giới hạn của A*

A* chọn đường có tổng số giây dự báo nhỏ nhất trên một bộ trọng số cố định tại thời điểm tham chiếu. Trong mã hiện tại, hàm ước lượng còn lại bằng 0, nên cách tìm kiếm tương đương Dijkstra về nguyên lý. Dự án sử dụng A* làm công cụ tìm đường; chưa có bằng chứng về một cải tiến thuật toán A* riêng. [S5]

Tốc độ của từng cạnh không được dự báo lại theo thời điểm xe thực sự đi vào cạnh đó trong cùng một lần tìm đường. Vì vậy, kết quả là đường nhanh nhất **theo bộ trọng số dự báo đang xét**, chưa phải đường nhanh nhất trong giao thông biến thiên liên tục. Khi lập kế hoạch, bộ đánh giá còn dùng chung thời điểm quan sát cho các chặng dự kiến; lúc thực thi, mô phỏng có thể lấy tuyến mới khi bắt đầu chặng tiếp theo. Đây là một nguồn khác biệt giữa kế hoạch và kết quả cuối ngày. [S3, S5]

### 2.3. Traffic V2: môi trường tốc độ tổng hợp dựa trên TRAIN

**Nguồn hiệu chỉnh.** `calibrate_traffic_v2.py` chỉ lấy quan sát có `temporal_split == train`, nhãn `observed_uber_hourly_mean`, tốc độ dương hữu hạn và phép ghép được duyệt về hình học lịch sử lẫn hướng đường. Tệp hiệu chỉnh ghi 78.749 quan sát trên 536 cạnh, thuộc 429 nhóm đoạn đường, từ 01–07/03/2019. Không dùng Uber VAL/TEST, đầu ra LightGBM hay chỉ tiêu của thuật toán điều phối để hiệu chỉnh. [S6]

Mỗi loại đường có bảng phân vị tốc độ theo ngày thường/cuối tuần và giờ địa phương New York. Khi dữ liệu không đủ, mã lần lượt gộp cùng giờ qua các ngày rồi gộp cả loại đường. Với loại đường không có nhãn TRAIN, mã dùng tốc độ tham chiếu giả định từ cấu hình V1, nhân theo tỷ lệ phân vị TRAIN toàn cục so với trung vị TRAIN toàn cục. Đây là giả định thay thế cho loại thiếu nhãn, không phải tốc độ đã được quan sát cho loại đó. Với cạnh có nhiều loại đường OSM, V2 cố định chọn loại có tốc độ tham chiếu nhỏ nhất.

**Sinh trường tốc độ theo cạnh và thời gian.** Với cạnh có hướng \(e\), chỉ số giờ tuyệt đối \(h\) và loại đường \(c\), có thể viết lại đúng phép tính trong `_knot` như sau:

$$
w_{c,j}=\frac{\rho_c^j}{\sqrt{\sum_{k=0}^{47}\rho_c^{2k}}},\qquad
Z_{e,h}=\sqrt{\alpha_c}\,P_e+
\sqrt{1-\alpha_c}\sum_{j=0}^{47}w_{c,j}\,\varepsilon_{e,h-j},
$$

$$
u_{e,h}=\Phi(Z_{e,h}),\qquad
V_{e,h}=\widetilde Q_{c,d(h),q(h)}(u_{e,h}).
$$

Ở đây, \(P_e\) là thành phần ngẫu nhiên cố định cho cạnh; \(\varepsilon_{e,h}\) là thành phần theo cạnh–giờ; \(\Phi\) là hàm phân phối chuẩn. Mã tạo các giá trị giả ngẫu nhiên chuẩn bằng SHA256 từ seed, tên thành phần và mã cạnh; thành phần theo giờ có thêm chỉ số giờ, rồi áp dụng biến đổi Box–Muller. Vì vậy, tốc độ tại cùng cạnh–thời gian không phụ thuộc thứ tự thuật toán gọi hàm. \(\widetilde Q\) nội suy tuyến tính bảng phân vị thực nghiệm; \(d(h),q(h)\) là loại ngày và giờ New York tại mốc giữa giờ UTC, tức \(3600h+1800\) giây.

Tham số \(\alpha_c\) ước lượng mức khác biệt bền vững giữa các cạnh; \(\rho_c\) lấy từ tương quan giờ liền kề sau khi loại trung bình riêng của cạnh khỏi phần dư logarit tốc độ so với trung vị bảng tương ứng. Cả hai được chặn trong khoảng 0–0,95; loại thiếu dữ liệu mượn tham số toàn cục. Các giờ liên tiếp dùng chung \(P_e\) và nhiều nhiễu \(\varepsilon\), tạo tương quan theo thời gian. Đây là tổng có trọng số trên cửa sổ 48 giờ trong mã, không phải quá trình AR(1) đệ quy; \(\rho_c\) cũng không phải tương quan được bảo đảm của tốc độ cuối cùng sau biến đổi phân vị.

**Nội suy và tích phân di chuyển.** Giữa hai mốc giữa giờ, V2 nội suy tốc độ tuyến tính. Nếu tốc độ tại lúc vào một khoảng là \(v_0\), độ dốc là \(a\), quãng đường đi sau \(\Delta\) giây là:

$$
v_e(t_0+s)=v_0+as,\qquad
\int_0^\Delta v_e(t_0+s)\,ds
=v_0\Delta+\tfrac12 a\Delta^2.
$$

Thời gian qua cạnh dài \(\ell_e\) thỏa \(\int_{t_0}^{t_0+\tau}v_e(t)\,dt=\ell_e\). Hàm `traverse_seconds` đi qua từng khoảng nội suy; nếu quãng đường còn lại \(r\) nằm trong khoảng hiện tại, mã dùng nghiệm ổn định \(\Delta=2r/(v_0+\sqrt{v_0^2+2ar})\). Do đó, nó không đơn thuần lấy chiều dài chia cho tốc độ lúc vào cạnh. `distance_during` dùng cùng tích phân để tính phần cạnh đã đi khi dừng ở 17:00. Tốc độ dùng m/s, chiều dài dùng mét và thời gian dùng giây. [S6, S9]

**Giới hạn mô hình tổng hợp.** Nội suy giữa giờ là quy ước mô hình hóa, không phải biến động dưới giờ đã học từ Uber. Các bảng chỉ trải từ phân vị 0,1% đến 99,9%; ngoài hai đầu, phép nội suy giữ giá trị biên. Chưa mô hình hóa cú sốc tương quan giữa các cạnh, hàng chờ, ùn tắc lan truyền hay tương tác xe. Bảng phân vị và tham số tương quan cùng được ước lượng trên một tuần TRAIN; kiểm tra phân phối trên TRAIN chỉ là kiểm tra hiệu chỉnh trong mẫu. V2 tách khỏi dự báo LightGBM về cách sinh thời gian thực thi, nhưng **không độc lập về nguồn dữ liệu hiệu chỉnh** và chưa được xác nhận là giao thông thực tế Manhattan.

<div style="page-break-after: always;"></div>

## 3. Greedy, ALNS và bộ máy mô phỏng phối hợp ra sao?

### 3.1. Greedy tạo phương án ban đầu

Greedy Fleet V2 thử hai thứ tự xử lý đơn: ưu tiên hạn chót rồi số kiện, và ưu tiên số kiện rồi hạn chót. Với mỗi đơn, thuật toán thử chèn vào các vị trí của chuyến đang dự kiến, gộp vào điểm lấy hàng cùng cửa hàng, hoặc thêm chuyến cho một nhân viên. Nó xét cả những chuyến tương lai sau khi nhân viên quay về kho. [S7]

Khi chèn cùng một đơn, Greedy ưu tiên phần trễ tăng thêm rồi thời gian di chuyển tăng thêm. Sau khi dựng xong hai phương án, nó chọn bằng bộ mục tiêu chung của toàn đội. Bởi vậy, đây là phương pháp đối chứng có xét nhiều nhân viên và nhiều chuyến; gọi nó là “chọn cửa hàng gần nhất” sẽ không đúng với mã hiện tại.

### 3.2. ALNS cải thiện phần kế hoạch còn được phép sửa

ALNS bắt đầu từ kết quả Greedy, tạm bỏ một nhóm đơn rồi chèn lại để tìm cách phân công và gom chuyến tốt hơn. Ba cách bỏ đơn là chọn ngẫu nhiên, chọn theo đóng góp làm tăng L̂ rồi T̂, và chọn các đơn liên quan (Related Removal). Cách thứ hai cố ý không xét Û trong điểm bỏ đơn phụ trợ, vì bỏ đơn sẽ làm Û tăng. Bộ mục tiêu chung khi đánh giá phương án vẫn giữ nguyên. [S8]

**Related Removal trong mã hiện tại** chọn ngẫu nhiên một đơn làm mốc trong các đơn đã có ở kế hoạch tạm, luôn bỏ đơn mốc, rồi xếp các đơn còn lại theo bộ khóa `(khác cửa hàng, độ gần theo thời gian tuyến, chênh lệch hạn chót, mã đơn)`. Cùng cửa hàng được ưu tiên trước và có độ gần bằng 0; khác cửa hàng dùng trung bình thời gian tuyến dự báo hai chiều giữa hai cửa hàng, tại thời điểm quan sát hiện tại. Chênh lệch hạn chót là trị tuyệt đối theo giây. Đây là so sánh lần lượt từng tiêu chí, không phải tổng có trọng số; không dùng khoảng cách đường chim bay hay chênh lệch số kiện. Sau bước bỏ, hai cách chèn lại là chọn phương án tốt nhất ngay và ưu tiên đơn có ít lựa chọn hoặc mất nhiều lợi ích nếu bỏ lỡ vị trí tốt nhất (`regret2`).

Tần suất chọn các cách này được điều chỉnh theo kết quả tìm kiếm. Thuật toán có thể tạm nhận phương án kém hơn với xác suất 5% khi U không đổi để tìm hướng mới, nhưng luôn giữ phương án tốt nhất đã gặp. Chuyến đã giao thực thi không bị tháo ra để tối ưu lại.

Mỗi lần tìm kiếm có giới hạn 40 vòng, 4.000 yêu cầu đánh giá và dừng sau 12 vòng không cải thiện; mỗi lần bỏ tối đa bốn đơn. Các giới hạn này áp dụng cho phần tìm kiếm, không bao trùm chi phí dựng Greedy ban đầu hay mọi chi phí tìm đường. Greedy đứng riêng và ALNS dùng chung quy tắc nghiệp vụ; ALNS được cấp thêm công tìm kiếm. Đây chưa phải so sánh hai thuật toán trong cùng ngân sách thời gian tính toán. [S8]

**Seed gốc và seed từng lần tìm kiếm khác nhau.** Hàm `observation_seed` lập danh sách gồm seed gốc 9101, `ctx.now.isoformat()`, danh sách mã đơn `PENDING` đã sắp xếp và danh sách cặp `(shipper_id, active_trip)` đã sắp xếp. Danh sách này được mã hóa JSON gọn, băm SHA256; tám byte đầu được đổi thành số nguyên không dấu theo thứ tự byte lớn trước, rồi truyền vào `random.Random`. Thời điểm trong `ctx.now` đã được chuẩn hóa UTC. Như vậy, seed gốc cố định không có nghĩa mọi lần điều phối đều khởi tạo bằng 9101. Hàm này không trực tiếp đưa seed giao thông hoặc giao thông tương lai vào phép băm; diễn biến đã quan sát vẫn có thể làm thời điểm và trạng thái đầu vào thay đổi. [S3, S8]

### 3.3. Một bộ đánh giá chung, hai loại thời gian

`SolutionEvaluator` kiểm tra sức chứa, đơn trùng, cửa hàng, thứ tự chuyến và khả năng về kho trước giờ kết thúc. Nó đánh giá phương án bằng **(Û, L̂, T̂)** dự báo; còn mô phỏng cuối ngày đo **(U, L, T)** từ thực thi. Đặc biệt, T̂ tính ngân sách di chuyển dự báo đầy đủ của các chuyến đã cam kết và đang dự kiến, còn T chỉ tính phần đã chạy đến 17:00, kể cả phần cạnh đang đi dở. Không nên so trực tiếp hai đại lượng như cùng một phép đo. [S3]

Các giới hạn cụ thể của `SolutionEvaluator` cần được hiểu như sau:

- **Phạm vi thông tin:** chỉ đánh giá các đơn đã xuất hiện, gồm đơn chờ, đã giao chuyến và đã lấy xong; thời điểm lấy xong đã quan sát được có thể dùng để tính L̂. Đơn chưa nằm trong phương án được tính vào Û nếu chưa có thời điểm hoàn thành trước hạn kết thúc, nhưng điều đó không chứng minh đơn không thể phục vụ bằng phương án khác.
- **Dự báo chuyến mới:** mọi chặng dự kiến dùng tuyến ở `ctx.now`, kể cả chuyến dự kiến bắt đầu muộn hơn. Mã cộng chờ đến lúc toàn bộ nhóm hàng tại điểm dừng sẵn sàng, cộng phục vụ, rồi kiểm tra dỡ xong không muộn hơn 17:00; hạn chót lấy hàng là mục tiêu mềm, không phải điều kiện loại mọi đơn trễ.
- **Ước lượng chuyến đang chạy:** từ thời điểm hiện tại, mã cộng lại toàn bộ chi phí dự báo gốc của chặng tới điểm lấy chưa hoàn thành; nếu đã ở điểm đó và đang chờ/lấy hàng thì bỏ phần đi tới nhưng vẫn tính lại toàn bộ công đoạn lấy. Sau đó cộng các chặng gốc còn lại, chặng về kho và toàn bộ thời gian dỡ; nếu đang dỡ thì chỉ cộng lại thời gian dỡ. Không trừ tiến độ cạnh hay phục vụ đã làm vì giao diện quan sát không cung cấp chúng.
- **Ý nghĩa “thận trọng”:** quy tắc trên có thể tính dư phần đã thực hiện, nhưng không phải chặn trên toán học của thời gian thực tế. Dự báo gốc vẫn có thể thấp hơn thời gian V2, và tuyến khi thực thi chặng sau có thể đổi. Chuyến dự báo dỡ kịp giờ vẫn có thể bị cắt ở 17:00.
- **Cam kết và cách tính T̂:** chỉ chuyến đến lượt xuất phát ngay của nhân viên rảnh mới được giao thực thi; chuyến tương lai chưa được giữ chỗ đơn. T̂ giữ toàn bộ ngân sách dự báo gốc của mọi chuyến đã gửi, kể cả chuyến đã xong hoặc bị cắt; không thay bằng thời gian thực tế, không tính chờ và phục vụ. Tại mốc kết thúc, Û/L̂ dùng kết quả lấy hàng đã biết, nhưng T̂ vẫn khác T. [S3]

### 3.4. Bộ máy mô phỏng thực thi và phản hồi

Mô phỏng vận hành theo sự kiện: đơn xuất hiện, xe khởi hành, đi hết cạnh, đến cửa hàng, chờ hàng, lấy xong và dỡ xong tại kho. Traffic V2 quyết định thời gian xe đi trên từng cạnh theo thời gian tuyệt đối. Cùng một hạt giống giao thông tạo cùng một môi trường cho cả hai thuật toán, dù chúng đến các cạnh vào những thời điểm khác nhau. [S6, S9]

Người lập kế hoạch không xem được đơn tương lai hay giao thông thực thi tương lai. Thời gian máy tính suy nghĩ được ghi riêng và không làm đồng hồ mô phỏng chạy tiếp. Giao diện hiện tại phát lại kết quả đã lưu, không chạy bộ tối ưu khi người dùng bấm chuẩn bị phát lại. [S1]

<div style="page-break-after: always;"></div>

## 4. Thực nghiệm: 300 trường hợp được thiết kế như thế nào?

### 4.1. Thiết kế so sánh theo cặp

Bộ cuối cùng có **4 mức đơn × 3 mức hạn chót × 5 hạt giống nhu cầu × 5 hạt giống giao thông = 300 trường hợp**. Mỗi trường hợp chạy cả Greedy và ALNS trên cùng dữ liệu đơn và cùng môi trường giao thông, tức 600 lượt thuật toán trong bộ so sánh chính. [S10]

| Yếu tố | Giá trị được giữ trong thiết kế |
|---|---|
| Số đơn trong ngày | 60, 100, 140, 180 |
| Hạn chót sau khi hàng sẵn sàng | 15, 30, 60 phút |
| Hạt giống nhu cầu | 11001–11005 |
| Hạt giống giao thông | 7301–7305 |
| Hạt giống gốc ALNS | 9101; seed mỗi lần tìm kiếm suy ra từ trạng thái theo mục 3.2 |
| Thời gian đơn xuất hiện | Lấy ngẫu nhiên đều theo giây từ 08:00 đến 14:00 |
| Thời gian chuẩn bị hàng | 0–20 phút sau khi đơn xuất hiện |
| Khoảng mô phỏng | 08:00–17:00 ngày 04/03/2019, giờ New York |

Mỗi ô “số đơn/hạn chót” có 25 cặp. Cùng hạt giống nhu cầu giữ nguyên cửa hàng, số kiện, thời điểm xuất hiện và sẵn sàng khi đổi hạn chót hoặc giao thông. Các mức số đơn dùng chung phần đầu của chuỗi sinh đơn. Thiết kế này giúp so sánh có kiểm soát, đồng thời tạo tương quan giữa các trường hợp; **300 cặp không phải 300 mẫu độc lập**.

### 4.2. Kết quả lưu trong dự án đã đủ 300 cặp

`summary.json` ghi nhận 300/300 cặp, gồm 48 cặp cũ được dùng lại nguyên trạng và 252 cặp mới. `verification.json` có trạng thái PASS; các kiểm tra bao gồm tính nhất quán dữ liệu, giới hạn tìm kiếm, đơn đã xuất hiện, sức chứa và mốc kết thúc. Ba cặp đại diện có kiểm tra chạy lại riêng; không cộng những lượt lặp này vào 300 cặp chính. [S11]

Một điểm dễ đọc nhầm: `config/dispatch_experiments.json` vẫn có trường trạng thái đề xuất và `not_run: true`. Tệp này giữ bản thiết kế ban đầu; bằng chứng hoàn thành nằm ở các tệp kết quả và xác minh, không nằm ở trường trạng thái cũ của cấu hình.

### 4.3. Kiểm tra riêng mô hình dự báo

Mô hình tốc độ triển khai học từ 78.749 quan sát theo giờ trên 536 đoạn có hướng, ngày 01–07/03/2019. Tập chọn cấu hình là 08–09/03; tập kiểm tra là 10–11/03, với các giờ không hợp lệ hoặc ngoài phạm vi thu thập được xử lý theo quy tắc dữ liệu. Ngoài chia theo thời gian, dự án còn giữ riêng các nhóm đoạn đường để kiểm tra khả năng dự báo trên đường chưa dùng huấn luyện. Mô hình cho phép kiểm tra thứ hai được lưu riêng. [S4]

| Phép kiểm tra trên tập TEST | LightGBM: sai số tốc độ trung bình | Đối chứng tốc độ trung vị TRAIN | LightGBM: sai số thời gian suy ra |
|---|---:|---:|---:|
| Giữ riêng thời gian | 1,90 mph | 5,20 mph | 5,44 giây/quan sát cạnh |
| Giữ riêng nhóm đoạn đường | 3,15 mph | 5,09 mph | 8,23 giây/quan sát cạnh |

Các số trên là sai số tuyệt đối trung bình. “Thời gian suy ra” lấy chiều dài chia cho tốc độ trung bình quan sát, không phải thời gian cả chuyến được đo trực tiếp. Kết quả giảm chất lượng khi gặp đường chưa học là dấu hiệu cần chú ý. Việc mô hình sinh được tốc độ cho toàn bộ 1.068 cạnh không chứng minh độ chính xác trên những cạnh chưa có nhãn. [S4]

**LightGBM TEST MAE không phải sai số thực thi của Traffic V2.** Cụ thể, sai số thời gian trong bảng là trung bình của \(\left|\ell_e/(0{,}44704\,\widehat v_i)-\ell_e/(0{,}44704\,v_i^{Uber})\right|\), với tốc độ tính bằng mph trên quan sát TEST Uber. Thời gian thực thi V2 lại giải tích phân trường tốc độ tổng hợp ở mục 2.3. Do đó, không được dùng 5,44 hoặc 8,23 giây làm sai số của mô phỏng, sai số cả tuyến, hay tham số bất định đã được kiểm chứng cho Late Risk. Muốn đo chênh lệch dự báo–thực thi V2 cần ghép các chặng hoặc cạnh thực sự được thực thi với dự báo tại đúng thời điểm tương ứng, rồi báo thành một phép đo riêng; bảng hiện tại chưa cung cấp phép đo đó. [S4, S6]

<div style="page-break-after: always;"></div>

## 5. Kết quả chính và giới hạn của kết luận

### 5.1. ALNS cải thiện rõ hơn khi lượng đơn tăng

Theo thứ tự U → L → T, ALNS **thắng 242 cặp (80,7%), hòa 31 (10,3%) và thua 27 (9,0%)**. Bảng dưới lấy trung bình theo trường hợp; L và T được đổi từ giây sang phút. T là tổng thời gian chạy xe của cả bốn nhân viên, nên có thể lớn hơn thời lượng một ngày làm việc của một người. [S12]

| Chỉ tiêu trung bình mỗi trường hợp | Greedy | ALNS | Thay đổi |
|---|---:|---:|---:|
| Đơn chưa lấy xong U | 0,830 | 0,097 | Giảm 0,733 đơn |
| Tổng phút trễ L | 2.634,69 | 1.719,95 | Giảm 34,7% |
| Tổng phút chạy xe T | 1.213,21 | 1.143,46 | Giảm 5,75% |
| Đơn lấy đúng hạn | 63,83 | 71,80 | Tăng 7,97 đơn |

Tỷ lệ giảm trong bảng là tỷ lệ giữa hai giá trị trung bình, không phải trung bình tỷ lệ giảm của từng cặp. Trên toàn bộ các lượt, số đơn chưa lấy giảm từ 249 xuống 29. ALNS giảm U ở 40 cặp và không làm U tăng ở cặp nào trong bộ này. [S12]

| Số đơn | ALNS thắng/hòa/thua, trên 75 cặp | U: Greedy → ALNS | Tổng phút trễ trung bình: Greedy → ALNS |
|---|---:|---:|---:|
| 60 | 27 / 31 / 17 | 0 → 0 | 14,06 → 13,21 |
| 100 | 66 / 0 / 9 | 0 → 0 | 197,62 → 125,34 |
| 140 | 74 / 0 / 1 | 0 → 0 | 2.258,36 → 1.236,44 |
| 180 | 75 / 0 / 0 | 3,32 → 0,39 | 8.068,71 → 5.504,79 |

Nhóm 60 đơn có ít dư địa cải thiện; nhóm 140–180 đơn cho thấy lợi ích rõ hơn của việc sắp xếp lại kế hoạch. Tuy nhiên, ở nhóm 180 đơn, tổng trễ vẫn lớn dù ALNS thắng toàn bộ. Thắng đối chứng không đồng nghĩa đạt mức phục vụ tốt. Việc U bằng 0 ở nhiều ô cũng chỉ chứng minh thuật toán đã lấy hết đơn trong những lượt đó; chưa chứng minh có thể lấy tất cả đúng hạn.

### 5.2. Những điểm cần giữ trong kết luận

**ALNS không luôn thắng khi thực thi.** Trong cùng một trạng thái và cùng bộ dự báo, nó giữ phương án dự báo tốt nhất, không kém phương án khởi tạo. Nhưng sau quyết định đầu tiên khác nhau, hai thuật toán đi vào các trạng thái khác nhau, gặp giao thông tại thời điểm khác nhau và có thể nhận đơn khác nhau. Vì vậy, 27 cặp thua không mâu thuẫn với quy tắc giữ phương án tốt nhất.

**Hoàn thành lấy hàng chưa phải hoàn tất đưa hàng về kho.** Tại 17:00, tổng hàng còn trên xe là 549 kiện với Greedy và 105 kiện với ALNS; số chuyến chưa xong lần lượt là 67 và 13. Các số này cộng qua nhiều lượt mô phỏng, không phải hàng tồn của một ngày duy nhất. [S12]

**Chi phí tính toán tăng.** Trong phép đo đã lưu, thời gian một quyết định ở phân vị 95 là khoảng 0,98 giây với Greedy và 2,47 giây với ALNS. Các lượt trộn cách chạy cũ, chạy hai tiến trình và bộ nhớ đệm dùng chung theo thứ tự Greedy rồi ALNS. Có thể báo đây là độ trễ quan sát được; chưa thể dùng để kết luận tỷ lệ nhanh/chậm trong điều kiện đo chuẩn. Mô phỏng cũng chưa tính hậu quả của việc đơn tiếp tục xuất hiện trong lúc máy suy nghĩ. [S12]

**Hiệu quả mới được chứng minh trong môi trường đã thiết kế.** Giao thông là tổng hợp, chỉ dựa trên một tuần TRAIN, chưa có ùn tắc lan truyền hay tương tác xe. Ngày mô phỏng nằm trong giai đoạn TRAIN; đây không phải kiểm tra điều phối trên giao thông thực tế ở ngày chưa từng thấy. Mạng OSM và Uber khác thời kỳ; một phần mạng thiếu nhãn. Năm hạt giống nhu cầu, năm hạt giống giao thông và một seed gốc ALNS, dù có suy ra seed riêng theo trạng thái, chưa đủ để khẳng định độ ổn định trước việc thay đổi seed gốc hoặc trên phạm vi rộng hơn. [S4, S6, S10]

<div style="page-break-after: always;"></div>

## 6. Đóng góp kỹ thuật chính và câu hỏi về Late Risk

### 6.1. Đóng góp kỹ thuật, thực nghiệm và giới hạn về tính mới

**Đóng góp kỹ thuật** là hệ thống điều phối động có thể kiểm tra từ dữ liệu, dự báo, lập kế hoạch đến thực thi. Những phần có cơ sở từ mã gồm:

1. **Nối dự báo tốc độ đoạn đường với điều phối nhiều chuyến.** Dự án chuyển tốc độ thành chi phí tìm đường, rồi dùng kết quả để phân công và gom đơn. Đường một chiều, sức chứa, chờ hàng và thời gian phục vụ được đưa vào cùng luồng xử lý.
2. **Xây dựng bộ đánh giá chung cho Greedy và ALNS.** Hai phương pháp chịu cùng quy tắc, cùng giới hạn thông tin và cùng cách tính mục tiêu. Dự án phân biệt kế hoạch còn sửa được với chuyến đã nhận, cũng như dự báo với thực thi.
3. **Triển khai ALNS cho điều phối theo trạng thái quan sát được.** Thuật toán cải thiện phần kế hoạch chưa cam kết, giữ phương án tốt nhất và có ngân sách tìm kiếm xác định; seed từng lần tìm kiếm được suy ra có thể tái lập.
4. **Xây dựng môi trường thực thi và công cụ truy vết.** Traffic V2, nhật ký sự kiện, dấu kiểm tra SHA256 và phát lại giúp phân biệt điều thuật toán dự báo với điều xảy ra trong mô phỏng. Đây là khả năng kỹ thuật của hệ thống, không phải xác nhận độ sát thực tế của giao thông. [S3–S9]

**Đóng góp thực nghiệm** là thiết kế so sánh theo cặp đủ 300 trường hợp, giữ cả trường hợp thua và chưa hoàn tất, cùng bằng chứng mô tả lợi ích và giới hạn theo tải. Kết quả 242 thắng, 31 hòa, 27 thua và các thống kê ở mục 5 hỗ trợ hiệu quả của cấu hình ALNS hiện tại so với Greedy hiện tại trong V2. Chúng chưa tách riêng tác dụng của trọng số thích nghi, từng cách bỏ/chèn đơn hoặc từng thành phần dự báo; muốn quy lợi ích cho từng thành phần cần thí nghiệm loại bỏ/thay thế riêng. [S10–S12]

**Tính mới nghiên cứu chưa được xác lập.** LightGBM, A*, Greedy và ALNS là các phương pháp được sử dụng trong dự án; chỉ ghép tên của chúng chưa đủ thành đóng góp nghiên cứu mới. Mã nguồn chứng minh được cách hiện thực, không tự chứng minh phương pháp chưa từng xuất hiện trong công trình trước. Bản rà soát này chưa đối chiếu tài liệu chuyên ngành để xác lập tính mới, chưa có bảo đảm tối ưu toàn cục hoặc kết quả xác nhận ngoài thực tế. Late Risk cũng chưa thể được tính là đóng góp đã hoàn thành.

### 6.2. Late Risk có thực sự cần thiết?

**Hiện chưa đủ bằng chứng để nói cần bổ sung một mô hình Late Risk riêng.** Trong luồng mã được rà soát, chưa có thành phần ước lượng xác suất trễ được huấn luyện và dùng để điều phối. Cơ chế hiện tại đã tính độ trễ dự báo L̂ và dùng hạn chót để sắp đơn. Vì vậy, Late Risk chỉ có ý nghĩa bổ sung nếu nó mô tả được điều mà một thời điểm dự báo đơn lẻ còn bỏ sót: mức bất định của thời gian lấy hàng xong.

Ví dụ, hai phương án đều dự báo lấy hàng trước hạn năm phút. Một phương án có thời gian đi khá ổn định; phương án kia thường chậm thêm mười phút khi giao thông xấu. Điểm dự báo giống nhau nhưng mức rủi ro khác nhau. Một đại lượng hợp lý để nghiên cứu là:

**Rủi ro trễ = xác suất lấy hàng xong sau hạn chót, với thông tin được phép biết lúc quyết định.**

Xác suất này phải phụ thuộc cả đơn, nhân viên và phương án chuyến đang xét. Nhãn “đơn trễ” từ lịch sử phản ánh cả chính sách đã phân công đơn đó. Mô hình chỉ học từ đặc điểm đơn rồi chấm điểm mọi cách phân công có thể không đánh giá đúng hậu quả của quyết định khác.

Sai lệch thời gian là động cơ để tìm hiểu, chưa phải bằng chứng Late Risk sẽ hữu ích. Trên TEST Uber chia theo thời gian, độ lệch có dấu của thời gian cạnh suy ra là khoảng −3,69 giây, theo quy ước dự báo trừ quan sát suy ra. Đây không phải MAE, không phải độ lệch thực thi V2, và không chỉ ra tỷ lệ trễ có thể giảm nhờ mô hình rủi ro. Việc hiệu chỉnh dự báo hoặc cộng thời gian dự phòng ở phần sau cũng chỉ là đề xuất cần kiểm chứng. [S4]

Late Risk có triển vọng nhất khi nhiều đơn đang sát hạn, sai số thay đổi theo tuyến hoặc giờ, và hệ thống còn lựa chọn khác để tránh trễ. Khi đội xe đã thiếu năng lực, nhận biết rủi ro không tự tạo thêm sức chứa. Các cờ cảnh báo cạnh thiếu dữ liệu hiện có cũng chưa phải xác suất trễ đã được kiểm chứng.

<div style="page-break-after: always;"></div>

## 7. Thí nghiệm nào có thể kiểm chứng lợi ích của Late Risk?

### 7.1. So sánh với phương án đơn giản trước

Đề xuất giữ nguyên mô hình tốc độ, thuật toán ALNS và quy tắc thực thi, rồi so bốn biến thể. **Đây là kế hoạch thí nghiệm mới, chưa phải kết quả đã chạy.**

| Biến thể | Cách xử lý thời gian và nguy cơ trễ | Câu hỏi kiểm chứng |
|---|---|---|
| A — Hiện tại | Dùng thời gian dự báo và L̂ như mã hiện tại | Mốc đối chứng |
| B — Dự phòng đơn giản | Cộng một khoảng hoặc nhân một hệ số thời gian cố định | Chỉ cần kế hoạch thận trọng hơn đã đủ chưa? |
| C — Dự phòng theo nhóm | Điều chỉnh theo giờ, tuyến hoặc nhóm sai số, khi đủ dữ liệu | Lợi ích đến từ phân nhóm sai số hay từ mô hình riêng? |
| D — Có Late Risk | Ước lượng xác suất trễ cho từng đơn trong phương án | Có vượt được B và C với chi phí hợp lý không? |

Tham số B, C và D phải chọn trên dữ liệu phát triển riêng. Có thể dùng 300 cặp hiện tại để khảo sát và thiết kế, nhưng khi đã dựa vào kết quả đó để chọn phương pháp thì không nên coi chúng là tập kiểm tra cuối cùng chưa từng được xem. Bộ kiểm tra mới cần nhu cầu và giao thông chưa dùng để điều chỉnh; tăng cả số ngày và số hạt giống độc lập nếu có thể.

### 7.2. Tách chất lượng dự báo khỏi lợi ích điều phối

Trước hết thu thông tin tại thời điểm giao chuyến: thời gian còn tới hạn, thời điểm hàng sẵn sàng, số điểm dừng, số kiện, tuyến dự báo và trạng thái nhân viên được phép quan sát. Sau khi thực thi mới gắn nhãn có lấy hàng trễ hay không. Chia dữ liệu theo cả ngày hoặc lượt mô phỏng; tránh đưa các bản gần giống của cùng chuỗi đơn sang cả tập học và tập kiểm tra.

Với mô hình xác suất, cần kiểm tra nhóm được báo rủi ro khoảng 20% có thực sự trễ xấp xỉ 20% hay không, đồng thời đo khả năng phân biệt đơn rủi ro cao và thấp. Độ chính xác phân loại chung có thể gây hiểu nhầm khi phần lớn đơn không trễ. Dữ liệu mô phỏng chỉ xác nhận mô hình học được rủi ro trong môi trường mô phỏng đó; muốn kết luận thực tế vẫn cần nhật ký vận hành thực tế.

Tiếp theo mới đo lợi ích khi đưa vào điều phối. Phép thử đầu tiên nên dùng rủi ro để hướng dẫn thứ tự thử hoặc cách phá hòa, vẫn giữ nguyên cách chấm **U → L → T**. Nếu thay L̂ bằng độ trễ kỳ vọng có xét bất định, phải ghi rõ đây là thay đổi mục tiêu dự báo và thử riêng. Nếu đồng thời đổi mục tiêu, ngân sách tìm kiếm và cách sinh giao thông, sẽ khó biết lợi ích đến từ đâu.

### 7.3. Đo kết quả và đặt điều kiện giữ lại thành phần mới

Chạy A–D theo cặp trong cùng môi trường giao thông và cùng dữ liệu đơn. Giữ ngân sách tìm kiếm như nhau, tính thêm chi phí suy luận rủi ro, dùng nhiều hạt giống ALNS và kiểm soát thứ tự chạy/bộ nhớ đệm. Báo U, tổng trễ, số đơn đúng hạn, mức trễ nặng, thời gian chạy xe, hàng chưa về kho và độ trễ ra quyết định. Phân tích chênh lệch theo ngày hoặc nhóm hạt giống; không coi mỗi đơn hay mỗi ô tương quan là mẫu độc lập.

Cần có cả nhóm nhiều thời gian dư, nhóm sát hạn nhưng còn khả năng phục vụ và nhóm quá tải. Có thể thử mức biến động giao thông tăng dần bằng cấu hình được định trước, giữ cách sinh thời gian thực thi tách khỏi đầu ra mô hình rủi ro. Phân tích riêng những đơn được dự báo đúng hạn nhưng thực tế trễ để xem thành phần mới có giảm đúng loại sai sót mà nó nhắm tới không.

Chỉ nên giữ Late Risk khi D cải thiện ổn định hơn cả B và C trên bộ kiểm tra mới, giảm trễ mà không làm tăng rõ rệt đơn chưa lấy hoặc hàng tồn, và chi phí quyết định phù hợp. Nếu một hệ số dự phòng đơn giản đạt kết quả tương đương, bằng chứng sẽ ủng hộ giải pháp đơn giản đó. Giá trị nghiên cứu nằm ở việc kiểm chứng được lựa chọn, không phụ thuộc thí nghiệm có ủng hộ Late Risk hay không.

### Nguồn đối chiếu trong dự án

Các ký hiệu dưới đây dẫn tới nguồn nội bộ; số liệu lấy từ kết quả đã lưu, không phải kết quả chạy lại toàn bộ 600 lượt khi viết tài liệu. Các ví dụ năm phút/mười phút ở mục 6 và mức xác suất 20% ở mục 7 chỉ minh họa khái niệm, không phải kết quả thực nghiệm. Phạm vi chưa thể xác minh từ các nguồn này gồm tính sát thực tế của V2, hiệu quả vận hành ngoài mô phỏng, tính mới so với nghiên cứu trước và lợi ích của Late Risk. Những nội dung đó được giữ ở dạng giới hạn hoặc câu hỏi nghiên cứu.

- **[S1]** [README và mô tả luồng hiện tại](../README.md).
- **[S2]** [Mạng đường](../data/road/metadata.json), [địa điểm](../data/scenarios/default_locations.json), [cấu hình mô phỏng](../config/simulation.json).
- **[S3]** [Quy tắc mục tiêu](../config/dispatch_contract.json), [bộ đánh giá phương án](../simulation/solution.py), [miền bài toán và chuẩn hóa UTC](../simulation/domain.py).
- **[S4]** [Thông tin mô hình tốc độ](../ml/artifacts/edge_speed_metadata.json), [kết quả dự báo](../ml/artifacts/edge_speed_metrics.json), [ghép dữ liệu Uber](../data/uber_movement/phase3d/metadata.json).
- **[S5]** [A* theo thời gian dự báo](../backend/routing/fastest.py), [dịch vụ tìm đường](../backend/routing/service.py).
- **[S6]** [Traffic V2](../simulation/traffic_v2.py), [mã hiệu chỉnh chỉ dùng TRAIN](../simulation/calibrate_traffic_v2.py), [cấu hình V2](../config/traffic_v2.json), [hiệu chỉnh và giới hạn](../data/simulation/traffic_v2/calibration.json).
- **[S7]** [Greedy Fleet V2](../simulation/greedy_fleet.py).
- **[S8]** [ALNS](../simulation/alns.py), [giới hạn tìm kiếm](../config/alns.json).
- **[S9]** [Bộ máy mô phỏng](../simulation/engine.py).
- **[S10]** [Thiết kế 300 cặp](../config/dispatch_experiments.json), [sinh đơn](../simulation/scenarios.py), [chạy thực nghiệm](../simulation/validate_final_experiments.py).
- **[S11]** [Tổng kết 300 cặp](../data/simulation/final_validation/summary.json), [xác minh](../data/simulation/final_validation/verification.json), [kiểm tra phát lại](../data/simulation/final_validation/replay_validation.json).
- **[S12]** [Phân tích kết quả theo cặp và theo nhóm](../data/simulation/final_validation/analysis.json).
