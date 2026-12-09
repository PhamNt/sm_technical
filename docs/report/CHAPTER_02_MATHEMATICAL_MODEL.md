# CHƯƠNG 2. PHÁT BIỂU BÀI TOÁN VÀ MÔ HÌNH TOÁN HỌC

## 2.1. Mô tả hệ thống thu gom

SmartLogistics-NYC xét bài toán thu gom hàng từ nhiều cửa hàng về một kho trung tâm trong một ngày hoạt động hữu hạn. Nhân viên xuất phát từ kho, ghé các cửa hàng theo thứ tự được phân công, lấy hàng và quay về kho dỡ hàng. Nhu cầu xuất hiện dần theo thời gian; do đó quyết định phân công phải được đưa ra trong điều kiện chưa biết toàn bộ nhu cầu còn lại của ngày.

Một yêu cầu thu gom, gọi là **Task**, xác định cửa hàng, số kiện cần lấy, thời điểm phát sinh, thời điểm hàng sẵn sàng và hạn hoàn tất lấy hàng. Một cửa hàng có thể phát sinh nhiều Task với thời gian và số lượng khác nhau. Vì vậy, Task là đơn vị phục vụ, còn cửa hàng là địa điểm phục vụ; hai khái niệm không đồng nhất.

**Shipper** là nhân viên thu gom có sức chứa hữu hạn. **Trip** là một chuyến do một nhân viên thực hiện, bắt đầu ở kho rỗng hàng và có kế hoạch quay về kho để dỡ hàng. **Stop** là một lần dừng tại cửa hàng, có thể phục vụ đồng thời nhiều Task của cửa hàng đó. Một nhân viên có thể thực hiện nhiều chuyến nối tiếp trong ngày.

Trạng thái Task chuyển từ chưa phát sinh sang chờ phân công, đã cam kết cho một chuyến và hoàn tất pickup. Trong mô hình hiện tại, trạng thái hoàn tất của Task được ghi nhận khi kết thúc phục vụ tại cửa hàng. Hàng đã lấy có thể vẫn còn trên xe; hoàn tất Task theo chỉ tiêu pickup không đồng nghĩa hàng đã được dỡ tại kho.

Bài toán cần xác định: Task nào được đưa vào kế hoạch, nhân viên và chuyến nào nhận Task, các Task nào được gộp tại một điểm dừng, và thứ tự các điểm dừng trong từng chuyến. Quyết định phải dung hòa ba ưu tiên: giảm số Task chưa hoàn tất pickup khi hết ngày, giảm tổng độ trễ pickup và giảm thời gian di chuyển của đội nhân viên.

## 2.2. Các giả định và phạm vi mô hình

### 2.2.1. Điều kiện nghiệp vụ

Mỗi Task là một đơn vị không chia nhỏ: toàn bộ số kiện phải do một chuyến nhận và được ghi nhận hoàn tất cùng một lần pickup. Task được hoàn tất pickup tối đa một lần. Không có chuyển hàng giữa nhân viên hoặc dỡ hàng tại cửa hàng. Vì tải chỉ tăng trong chuyến và được giải phóng tại kho, tổng lượng hàng của chuyến phải không vượt sức chứa nhân viên.

Nhân viên chỉ bắt đầu chuyến khi đang rảnh, ở kho, không có chuyến đang hoạt động và có tải bằng không. Chuyến kế tiếp chỉ có thể bắt đầu sau khi chuyến trước quay về và dỡ xong hàng. Deadline áp dụng tại thời điểm hoàn tất pickup. Vi phạm deadline được phép và phát sinh độ trễ; deadline không phải điều kiện cứng để loại mọi phương án giao trễ.

Khi một chuyến được cam kết, danh sách Task và thứ tự điểm dừng của chuyến được bảo vệ. Task đã cam kết không được chuyển sang nhân viên khác. Quy tắc này không có nghĩa mọi đường đi chi tiết trên đồ thị đã bị khóa từ đầu chuyến: đường đi cho chặng tiếp theo được xác định khi bắt đầu chặng bằng dự báo tại thời điểm đó.

### 2.2.2. Giả định toán học

Vị trí kho và cửa hàng được cố định trên mạng đường trong ngày; số kiện là số nguyên dương. Thời gian phục vụ là hàm xác định của số kiện. Một điểm dừng gộp nhiều Task chỉ bắt đầu phục vụ khi tất cả Task trong nhóm đã sẵn sàng; các Task đó có cùng thời điểm hoàn tất pickup. Không mô hình hóa việc phục vụ trước một phần nhóm rồi chờ phần còn lại.

Không đặt thêm giới hạn số nhân viên phục vụ đồng thời tại một cửa hàng hay số xe dỡ đồng thời ở kho. Mô hình hiện tại không biểu diễn hàng đợi tại cửa hàng, giới hạn bến dỡ, nghỉ giữa ca, chi phí tiền tệ hoặc cân bằng khối lượng công việc. Những ràng buộc này không được ngầm bổ sung như điều kiện của một bài toán VRP tiêu chuẩn.

### 2.2.3. Phạm vi triển khai và đánh giá

Cấu hình cơ sở sử dụng một kho, 20 cửa hàng, bốn nhân viên có sức chứa 10 kiện; Task có 1–5 kiện. Ngày hoạt động theo giờ America/New_York bắt đầu lúc 08:00 và kết thúc lúc 17:00. Đây là tham số kịch bản, không phải giới hạn tổng quát của mô hình. Các địa điểm mang vai trò kho/cửa hàng là điểm kịch bản trên node OSM, không phải tập doanh nghiệp đã được xác minh. Nhu cầu Task là nhu cầu mô phỏng được sinh theo cấu hình và seed, không phải nhật ký đơn hàng quan sát ngoài thực tế.

Chỉ Task đã phát sinh và trạng thái quan sát được mới được dùng để lập kế hoạch. Bộ điều phối không truy cập Task tương lai, hàng đợi sự kiện hoặc trường giao thông thực thi tương lai. Thời gian thực thi được tạo bởi Traffic V2, một thế giới mô phỏng có hiệu chỉnh từ dữ liệu TRAIN. Tính độc lập ở đây là độc lập với đầu ra dự báo dùng để điều phối, không phải khẳng định hai nguồn dữ liệu độc lập thống kê hay Traffic V2 là giao thông thực đo.

Thời điểm hết ngày là ranh giới đánh giá cố định. Hệ thống không tiếp tục chạy cho đến khi mọi xe trở về kho. Kế hoạch mới phải dự báo dỡ xong hàng trước hoặc đúng ranh giới này, nhưng sai số dự báo có thể khiến chuyến thực thi chưa hoàn tất. Khi đó, phần công việc còn lại bị cắt tại horizon và được báo cáo tương ứng.

## 2.3. Mô hình mạng lưới giao thông

Mạng đường được biểu diễn bằng đa đồ thị có hướng

$$
G=(V,E),\qquad e=(u,v,k)\in E,
$$

trong đó $V$ là tập node đường, $u,v\in V$ là hai đầu cạnh và $k$ phân biệt các cạnh song song cùng hướng. Mỗi cạnh có chiều dài $\ell_e>0$, đơn vị mét. Đồ thị làm việc dùng cho điều phối là `manhattan_working.graphml`, gồm 555 node và 1.068 cạnh có hướng; cần phân biệt với đồ thị gốc dùng để minh họa toàn bộ vùng nghiên cứu.

Gọi $\widehat v_e(t)>0$ là tốc độ dự báo trên cạnh tại thời điểm tham chiếu $t$, tính bằng m/s. Nếu đầu ra tốc độ dùng mph thì đổi đơn vị bằng hệ số $0.44704$. Trọng số dự báo là

$$
\widehat\tau_e(t)=\frac{\ell_e}{\widehat v_e(t)}.
$$

Gọi $\nu(a)\in V$ là node gắn với địa điểm $a$, và $\mathcal P_{ab}$ là tập đường đi có hướng từ $\nu(a)$ đến $\nu(b)$. Chi phí dự báo giữa hai địa điểm là

$$
\widehat\tau_{ab}(t)=\min_{p\in\mathcal P_{ab}}
\sum_{e\in p}\widehat\tau_e(t).
$$

Trong một lần đánh giá phương án tại $t$, mọi chặng dự kiến dùng cùng snapshot dự báo tại $t$, kể cả chặng thuộc chuyến dự kiến khởi hành muộn hơn. Không thay trọng số bằng dự báo tại thời điểm vào từng cạnh. Do đó, kết quả định tuyến là tối ưu đối với trọng số snapshot; không bảo đảm là đường đi nhanh nhất trong thực thi. Chi phí có hướng nên nói chung $\widehat\tau_{ab}(t)\ne\widehat\tau_{ba}(t)$.

Để phân biệt, gọi $v_e^{\mathrm{exec}}(s;\omega)>0$ là tốc độ thực thi tại thời gian $s$ trong hiện thực giao thông mô phỏng $\omega$. Traffic V2 tạo trường tốc độ biến thiên liên tục từng đoạn tuyến tính. Thời gian đi hết cạnh khi vào cạnh lúc $a$ thỏa

$$
\tau_e^{\mathrm{exec}}(a;\omega)
=\inf\left\{h\ge0:\int_a^{a+h}v_e^{\mathrm{exec}}(s;\omega)\,ds\ge\ell_e\right\}.
$$

Công thức này tích lũy quãng đường theo tốc độ thay đổi trong lúc di chuyển, khác với lấy chiều dài chia cho tốc độ ở đầu cạnh. Khi thực thi một chặng, đường đi được chọn bằng snapshot dự báo lúc xuất phát chặng; thời lượng trên từng cạnh của đường đi đó do Traffic V2 quyết định. Trình tự ghé cửa hàng vẫn tuân theo chuyến đã cam kết.

## 2.4. Ký hiệu toán học và các tham số

Thời điểm được biểu diễn trên cùng trục thời gian tuyệt đối; hiệu hai thời điểm tính bằng giây. Múi giờ America/New_York dùng để diễn giải lịch hoạt động. Dấu mũ chỉ đại lượng dự báo; đại lượng thực thi được nêu rõ trong ngữ cảnh hoặc có chỉ số `exec`.

| Ký hiệu | Ý nghĩa và miền giá trị |
|---|---|
| $V,E,e,\ell_e$ | Tập node, cạnh có hướng, cạnh cụ thể và chiều dài cạnh (m) |
| $\mathcal S,0$ | Tập cửa hàng và địa điểm kho trung tâm |
| $\mathcal K$; $h\in\mathcal K$ | Tập nhân viên và chỉ số nhân viên |
| $\mathcal I$; $i\in\mathcal I$ | Tập Task của hiện thực nhu cầu và chỉ số Task; toàn bộ tập này không được biết trước bởi bộ điều phối |
| $s_i,q_i$ | Cửa hàng của Task $i$; số kiện $q_i\in\mathbb Z_{>0}$ |
| $Q_h$ | Sức chứa nhân viên $h$, đơn vị kiện |
| $r_i,a_i,d_i$ | Release time, ready time và deadline của Task $i$, với $r_i\le a_i\le d_i$ |
| $t_0,H,t$ | Thời điểm bắt đầu ngày, kết thúc ngày và thời điểm ra quyết định |
| $\mathcal I_t$ | Tập Task đã phát sinh: $\{i\in\mathcal I:r_i\le t\}$ |
| $\mathcal P_t,\mathcal A_t,\mathcal C_t$ | Các Task đã phát sinh lần lượt đang chờ chưa cam kết, đã cam kết chưa pickup xong, và đã pickup xong |
| $\mathcal F_t,S_t$ | Tập chuyến đã cam kết và phương án chuyến chưa cam kết tại $t$ |
| $m_h,j,p,n_{hj}$ | Số chuyến dự kiến của nhân viên $h$, chỉ số chuyến, chỉ số điểm dừng và số điểm dừng của chuyến $(h,j)$ |
| $s_{hjp},B_{hjp},q_{hjp},q_{hj}$ | Cửa hàng, tập Task và số kiện của điểm dừng; tổng số kiện của chuyến |
| $x_{ihj},z_i$ | Biến nhị phân phân công Task vào chuyến và để Task chưa được phân công trong phương án hiện tại |
| $\widehat b_{hj},\widehat A_{hjp},\widehat B_{hjp},\widehat C_{hjp}$ | Thời điểm dự báo bắt đầu chuyến, đến điểm dừng, bắt đầu và hoàn tất phục vụ |
| $\widehat R_{hj},\widehat D_{hj},\widehat\alpha_h(t)$ | Thời điểm dự báo về kho, dỡ xong và sẵn sàng nhận chuyến tiếp của nhân viên |
| $c_i,\widehat c_i(t;S_t)$ | Thời điểm pickup thực tế và thời điểm pickup đã biết hoặc dự báo trong phương án; lấy $+\infty$ khi không có hoàn tất tương ứng |
| $g(q),u(q)$ | Thời lượng pickup và dỡ hàng cho $q$ kiện (giây) |
| $\widehat v_e,\widehat\tau_e,\widehat\tau_{ab}$ | Tốc độ, thời gian cạnh và thời gian đường đi dự báo |
| $\omega,v_e^{\mathrm{exec}},\tau_e^{\mathrm{exec}}$ | Hiện thực giao thông, tốc độ và thời gian cạnh thực thi |
| $U,L,T$; $\widehat U_t,\widehat L_t,\widehat T_t$ | Bộ mục tiêu thực thi tại $H$ và bộ mục tiêu đánh giá phương án tại $t$ |

Các ký hiệu phụ cho trạng thái quan sát, chính sách và các khoảng di chuyển được định nghĩa ngay khi sử dụng dưới đây.

Trong cấu hình cơ sở, thời gian phục vụ là

$$
g(q)=60+15q,\qquad u(q)=120+5q,
$$

đơn vị giây. Chi phí cố định 60 giây được tính một lần cho mỗi điểm dừng, không phải một lần cho từng Task nếu nhiều Task được gộp. Các hệ số này là giả định phục vụ của kịch bản.

## 2.5. Biến quyết định và biểu diễn phương án

### 2.5.1. Phân công Task nguyên khối

Tại thời điểm $t$, ba tập $\mathcal P_t,\mathcal A_t,\mathcal C_t$ phân hoạch $\mathcal I_t$. Chỉ Task thuộc $\mathcal P_t$ được đưa vào phần kế hoạch có thể thay đổi. Với mỗi nhân viên $h$, đánh số các chuyến dự kiến của họ là $j=1,\ldots,m_h$. Số $m_h$ là một phần của phương án; có thể bằng không.

Đặt $x_{ihj}=1$ nếu toàn bộ Task $i\in\mathcal P_t$ được phân công cho chuyến $(h,j)$ và bằng không trong trường hợp còn lại. Đặt $z_i=1$ nếu Task đó chưa được phân công trong phương án đang xét. Khi đó

$$
\sum_{h\in\mathcal K}\sum_{j=1}^{m_h}x_{ihj}+z_i=1,
\qquad x_{ihj},z_i\in\{0,1\},\quad i\in\mathcal P_t.
$$

$z_i=1$ không chứng minh Task bất khả thi toàn cục và cũng không phải quyết định hủy vĩnh viễn. Task vẫn có thể được xem xét ở lần lập kế hoạch tiếp theo. Hơn nữa, tổng $z_i$ không tự động bằng số Task chưa hoàn tất của toàn đội, vì Task đã cam kết nhưng dự báo không pickup kịp horizon cũng ảnh hưởng mục tiêu.

### 2.5.2. Chuyến có thứ tự và điểm dừng gộp

Chuyến $(h,j)$ được biểu diễn bằng dãy có thứ tự

$$
P_{hj}=\big((s_{hj1},B_{hj1}),\ldots,(s_{hj n_{hj}},B_{hj n_{hj}})\big),
\qquad n_{hj}\ge1.
$$

Mỗi $B_{hjp}$ là tập Task không rỗng, cùng thuộc cửa hàng $s_{hjp}$. Task có $x_{ihj}=1$ xuất hiện đúng một lần trong các tập $B_{hjp}$ của chuyến; không xuất hiện trong chuyến khác. Đặt

$$
q_{hjp}=\sum_{i\in B_{hjp}}q_i,\qquad
q_{hj}=\sum_{p=1}^{n_{hj}}q_{hjp}.
$$

Dãy địa điểm tương ứng là kho, các cửa hàng theo thứ tự trên, rồi kho. Cho phép một cửa hàng xuất hiện nhiều lần với các nhóm Task khác nhau. Gộp các Task tại cùng cửa hàng là một lựa chọn, không phải yêu cầu bắt buộc. Gộp có thể giảm số lần dừng nhưng cũng có thể tăng thời gian chờ vì phải đợi Task có ready time muộn nhất.

Phương án $S_t$ gồm các dãy chuyến của mọi nhân viên cùng các Task chưa phân công. Thứ tự tương đối các chuyến của cùng một nhân viên có ý nghĩa lịch trình; thứ tự lưu các chuyến thuộc hai nhân viên khác nhau không buộc họ phải chạy nối tiếp nhau.

### 2.5.3. Quan hệ với cấu trúc nghiệm thực tế

Các biến nhị phân trên dùng để diễn đạt ý nghĩa phân công. Chương này không xây dựng một MILP được triển khai trong dự án. Greedy Fleet V2 và ALNS Online V1 thực tế thao tác trên các dãy `TripPlan`, mỗi chuyến chứa dãy `StopPlan` và danh sách Task nguyên khối. Thời gian được tính bằng bộ đánh giá lịch trình chung, không phải các biến liên tục tự do do bộ giải chính xác tối ưu.

Tập $\mathcal F_t$ gồm các chuyến đã được gửi thực thi, kể cả chuyến đã hoàn tất; phần này là dữ kiện cố định của bài toán tại $t$. Chỉ $S_t$ có thể được xây dựng lại. Một chuyến tương lai trong $S_t$ chưa đặt giữ nhân viên hoặc Task. Hệ thống chỉ cam kết chuyến đầu đến hạn bắt đầu ngay của nhân viên đang rảnh ở kho. Việc phân biệt dự kiến và cam kết cho phép điều chỉnh trước Task mới mà không sửa công việc đã nhận.

## 2.6. Hàm mục tiêu

### 2.6.1. Mục tiêu thực thi cuối ngày

Đặt $c_i=+\infty$ nếu Task $i$ không hoàn tất pickup trước khi mô phỏng kết thúc. Tập Task pickup xong tại horizon là

$$
\mathcal C_H=\{i\in\mathcal I_H:c_i\le H\}.
$$

Ba thành phần mục tiêu được xác định bởi

$$
U=|\mathcal I_H\setminus\mathcal C_H|,
\qquad
L=\sum_{i\in\mathcal C_H}\max(0,c_i-d_i).
$$

$U$ đếm Task, không đếm kiện. $L$ là tổng số giây trễ của Task đã pickup xong, không bao gồm mức phạt trễ giả định cho Task chưa hoàn tất. Vì thế không được diễn giải $L$ thấp là tốt nếu $U$ đã tăng.

Để mô tả chi phí di chuyển, gọi $\mathcal M_h$ là tập các lần đi vào cạnh của nhân viên $h$ trong ngày. Với mỗi lần $b\in\mathcal M_h$, đặt $\eta_b$ là thời điểm vào cạnh và $\xi_b$ là thời điểm ra cạnh theo diễn tiến thực thi. Nếu cạnh chưa đi hết khi dừng mô phỏng, chỉ khoảng trước $H$ được tính. Khi đó

$$
T=\sum_{h\in\mathcal K}\sum_{b\in\mathcal M_h}
\max\big(0,\min(\xi_b,H)-\eta_b\big).
$$

Đây là tổng thời gian di chuyển của toàn đội, gồm cạnh đã hoàn tất và thời gian đã trôi qua trên cạnh đang đi tại horizon. Không cộng thời gian chờ, pickup hoặc dỡ hàng vào $T$. Các thời lượng đó vẫn tác động đến khả năng phục vụ và độ trễ.

Bài toán có tiêu chí

$$
\min_{\mathrm{lex}}(U,L,T).
$$

Hai phương án được so sánh ở thành phần đầu tiên khác nhau: ưu tiên $U$ nhỏ hơn, tiếp đến $L$ khi $U$ bằng nhau, cuối cùng $T$ khi cả $U,L$ bằng nhau. Không có trọng số chuyển đổi giữa Task và giây. Đây là ưu tiên nghiệp vụ mạnh: giảm một Task chưa phục vụ được ưu tiên trước mọi cải thiện ở hai thành phần sau.

Vì nhu cầu và giao thông thực thi tương lai chưa biết, biểu thức trên là tiêu chí đánh giá kết quả của chính sách điều phối. Hệ thống không trực tiếp giải bài toán toàn tri cuối ngày, không giải tối ưu kỳ vọng trên phân phối mọi tương lai, và không tuyên bố nghiệm tối ưu toàn cục.

### 2.6.2. Mục tiêu dự báo tại thời điểm quyết định

Với $i\in\mathcal I_t$, $\widehat c_i(t;S_t)$ lấy thời điểm thực đã quan sát nếu Task đã pickup xong; lấy thời điểm được cập nhật dự báo nếu Task thuộc chuyến đang cam kết; lấy lịch dự báo nếu Task thuộc $S_t$; và bằng $+\infty$ nếu không có dự báo hoàn tất. Đặt

$$
\widehat{\mathcal C}_t(S_t)=
\{i\in\mathcal I_t:\widehat c_i(t;S_t)\le H\}.
$$

Bộ đánh giá tính

$$
\widehat U_t=|\mathcal I_t\setminus\widehat{\mathcal C}_t(S_t)|,
\qquad
\widehat L_t=\sum_{i\in\widehat{\mathcal C}_t(S_t)}
\max(0,\widehat c_i(t;S_t)-d_i).
$$

Gọi $\widehat\Theta_f^{\mathrm{commit}}$ là tổng thời gian di chuyển dự báo toàn chuyến được lưu nguyên tại thời điểm cam kết chuyến $f\in\mathcal F_t$. Gọi $\widehat\Theta_{hj}(t)$ là tổng thời gian di chuyển dự báo toàn chuyến dự kiến $(h,j)$, gồm chặng về kho. Khi đó

$$
\widehat T_t=
\sum_{f\in\mathcal F_t}\widehat\Theta_f^{\mathrm{commit}}
+\sum_{h\in\mathcal K}\sum_{j=1}^{m_h}\widehat\Theta_{hj}(t).
$$

Ngân sách dự báo của chuyến đã cam kết được giữ nguyên, kể cả khi chuyến đã hoàn tất hoặc bị cắt tại horizon. Không thay ngân sách này bằng thời gian thực tế đã chạy, không chỉ tính phần còn lại và không cắt theo horizon. Bởi vậy $\widehat T_t$ không đồng nhất với chỉ tiêu thời gian dự báo tích lũy trên các cạnh đã thực thi trong báo cáo của engine.

Tại $t=H$, các Task chưa hoàn tất không được coi là sẽ hoàn tất sau horizon; $\widehat U_H,\widehat L_H$ phản ánh kết quả pickup đã biết, nhưng $\widehat T_H$ vẫn là ngân sách dự báo toàn chuyến. Không có đẳng thức tổng quát $\widehat T_H=T$.

Greedy Fleet V2 so sánh các cách chèn **cùng một Task** bằng khóa cục bộ $(\Delta\widehat L_t,\Delta\widehat T_t)$. Các phương án hoàn chỉnh của đội được so sánh bằng bộ ba $(\widehat U_t,\widehat L_t,\widehat T_t)$. ALNS dùng cùng bộ đánh giá và giữ nghiệm tốt nhất theo bộ ba này; việc có thể chấp nhận một bước trung gian kém hơn để tìm kiếm không thay đổi định nghĩa mục tiêu.

## 2.7. Các ràng buộc

### 2.7.1. Phân công duy nhất, nguyên khối và đúng địa điểm

Với mọi Task đang chờ, các điều kiện là

$$
\sum_{h\in\mathcal K}\sum_{j=1}^{m_h}x_{ihj}\le1,
\qquad i\in B_{hjp}\Longrightarrow s_i=s_{hjp},
\qquad B_{hjp}\subseteq\mathcal P_t.
$$

Các tập Task của các điểm dừng phân biệt không giao nhau. Lượng hàng phân công từ Task $i$ cho chuyến $(h,j)$ là $q_i x_{ihj}\in\{0,q_i\}$; không có lượng nằm giữa. Task thuộc $\mathcal A_t\cup\mathcal C_t$ không được đưa lại vào $S_t$. Khi pickup hoàn tất, toàn bộ $q_i$ được cộng vào tải và Task được đánh dấu hoàn tất một lần.

### 2.7.2. Sức chứa

Mỗi chuyến thỏa

$$
q_{hj}=\sum_{i\in\mathcal P_t}q_i x_{ihj}\le Q_h.
$$

Do bắt đầu với tải bằng không và không dỡ giữa chuyến, tải sau điểm dừng $p$ là $\sum_{b=1}^{p}q_{hjb}\le Q_h$. Không cần bổ sung biến chia nhỏ hàng hoặc chuyển tải để biểu diễn nghiệp vụ hiện tại.

### 2.7.3. Phát sinh và khả năng sử dụng thông tin

Điều kiện đủ tư cách được xét trong kế hoạch là

$$
x_{ihj}=1\Longrightarrow i\in\mathcal P_t\subseteq\mathcal I_t,
\qquad r_i\le t.
$$

Có thể cam kết Task đã phát sinh nhưng chưa sẵn sàng; nhân viên sẽ chờ tại điểm dừng. Tuy nhiên, Task chưa phát sinh không được đặt trước vào chuyến dù bộ mô phỏng đã lưu toàn bộ kịch bản để tái lập thực nghiệm.

### 2.7.4. Di chuyển, chờ và hoàn tất phục vụ

Đặt $s_{hj0}=0$ và $\widehat C_{hj0}=\widehat b_{hj}$. Với $p=1,\ldots,n_{hj}$, lịch dự báo được tính đệ quy:

$$
\widehat A_{hjp}=\widehat C_{hj,p-1}
+\widehat\tau_{s_{hj,p-1},s_{hjp}}(t),
$$

$$
\widehat B_{hjp}=\max\left(\widehat A_{hjp},\max_{i\in B_{hjp}}a_i\right),
\qquad
\widehat C_{hjp}=\widehat B_{hjp}+g(q_{hjp}).
$$

Mỗi $i\in B_{hjp}$ có $\widehat c_i(t;S_t)=\widehat C_{hjp}$. Thời gian chờ là $\widehat B_{hjp}-\widehat A_{hjp}\ge0$. Như vậy, thời điểm hoàn tất pickup có tính đến di chuyển, chờ hàng sẵn sàng và thời gian phục vụ. Thời điểm đến cửa hàng không được dùng thay cho thời điểm hoàn tất.

Trong thực thi, gọi $A_{hjp}$ là thời điểm đến, $b^{\mathrm{svc}}_{hjp}$ là thời điểm bắt đầu phục vụ và $C_{hjp}$ là thời điểm hoàn tất phục vụ thực tế. Tập Task vẫn được ký hiệu là $B_{hjp}$. Quy tắc phục vụ là:

$$
b^{\mathrm{svc}}_{hjp}=\max\left(A_{hjp},\max_{i\in B_{hjp}}a_i\right),
\qquad C_{hjp}=b^{\mathrm{svc}}_{hjp}+g(q_{hjp}).
$$

Thời điểm đến thực tế được xác định bởi diễn tiến trên các cạnh theo Traffic V2, không thay bằng lịch dự báo. Nếu sự kiện hoàn tất nằm sau $H$, Task không được ghi nhận hoàn tất trong ngày.

### 2.7.5. Về kho, dỡ hàng và chuyến nối tiếp

Sau điểm dừng cuối, lịch dự báo là

$$
\widehat R_{hj}=\widehat C_{hj n_{hj}}+
\widehat\tau_{s_{hj n_{hj}},0}(t),
\qquad
\widehat D_{hj}=\widehat R_{hj}+u(q_{hj}).
$$

Gọi $\widehat\alpha_h(t)$ là thời điểm sẵn sàng dự báo sau cam kết đang thực thi. Nếu nhân viên đang rảnh, rỗng hàng tại kho thì $\widehat\alpha_h(t)=t$. Bộ đánh giá lập lịch sớm nhất theo thứ tự chuyến:

$$
\widehat b_{h1}=\widehat\alpha_h(t),\qquad
\widehat b_{h,j+1}=\widehat D_{hj},\quad j=1,\ldots,m_h-1.
$$

Đây là quy tắc triển khai cụ thể, mạnh hơn điều kiện không chồng lấn $\widehat b_{h,j+1}\ge\widehat D_{hj}$. Bộ tìm kiếm không tối ưu một biến trì hoãn khởi hành tùy ý. Thực thi cũng chỉ cho phép bắt đầu chuyến tiếp sau dỡ xong chuyến trước, nhưng có thể chờ quyết định mới; không buộc khởi hành ngay nếu chưa có chuyến được gửi.

Đối với cam kết đang chạy, $\widehat\alpha_h(t)$ được cập nhật từ quan sát hiện tại: nếu đang di chuyển, đánh giá lại đầy đủ chặng còn đang đi từ thời điểm quan sát; nếu đã ở điểm dừng, tính lại đầy đủ phần phục vụ cần thiết; sau đó dùng các chi phí chặng gốc cho phần còn lại, thời gian chờ và dỡ hàng. Facade không cung cấp tiến độ cạnh hay thời điểm bắt đầu phục vụ. Đây là xấp xỉ bảo thủ trong phạm vi dự báo, không phải cận trên được bảo đảm đối với giao thông thực thi.

### 2.7.6. Tương thích mạng đường

Với từng cặp địa điểm kế tiếp $a,b$ của chuyến, phải tồn tại đường đi $p\in\mathcal P_{ab}$. Các cạnh liên tiếp nối đúng đầu mút và đúng chiều; phải giữ khóa $k$ của cạnh được chọn khi có cạnh song song. Cửa hàng trùng nhau liên tiếp có thể có chặng rỗng, chi phí di chuyển bằng không, nhưng mỗi điểm dừng vẫn có thời gian phục vụ riêng.

Không áp đặt điều kiện mỗi cửa hàng chỉ được ghé một lần trong ngày. Quy tắc duy nhất một lần áp dụng cho Task; các vòng đường đi hoặc lần ghé lại cửa hàng không tự động là vi phạm.

### 2.7.7. Horizon và deadline mềm

Mọi chuyến dự kiến được chấp nhận bởi bộ đánh giá chung phải thỏa

$$
\widehat D_{hj}\le H.
$$

Điều kiện này bao gồm chặng quay về và dỡ hàng. Nó là tính khả thi **theo dự báo**, không phải cam kết rằng mọi hiện thực Traffic V2 đều dỡ xong trước $H$. Engine thực thi đến ranh giới cố định và đánh dấu chuyến còn hoạt động là bị cắt; không sửa số liệu để ép thỏa lịch dự báo.

Không áp đặt $\widehat c_i\le d_i$ như ràng buộc cứng. Độ trễ được tính bằng phần dương trong mục tiêu. Một Task pickup xong đúng $H$ được tính hoàn tất, vì sự kiện pickup tại cùng mốc thời gian được xử lý trước sự kiện kết thúc ngày. Task đang phục vụ nhưng chưa kết thúc tại $H$ vẫn thuộc $U$.

### 2.7.8. Cam kết và điều kiện gửi chuyến

Với mọi chuyến $f$ đã thuộc $\mathcal F_t$, dãy điểm dừng và danh sách Task tại các lần quyết định sau phải bằng giá trị đã cam kết. Không được xóa, thêm, đổi thứ tự Task/điểm dừng của chuyến này trong tìm kiếm.

Một chuyến dự kiến $(h,1)$ chỉ có thể được gửi tại $t$ nếu $\widehat b_{h1}=t$, nhân viên đang rảnh, ở kho, tải bằng không và không có chuyến hoạt động. Trước khi gửi phải kiểm tra lại trạng thái hiện tại để tránh phân công trùng do dùng quan sát cũ. Các chuyến còn lại tiếp tục là dự kiến, chưa giữ chỗ tài nguyên.

### 2.7.9. Không nhìn trước tương lai

Gọi $\mathcal H_t$ là lịch sử thông tin được phép quan sát đến $t$, cùng dữ liệu tĩnh và mô hình dự báo đã có. Gọi $\pi$ là chính sách lập kế hoạch; $\zeta_t$ là nguồn ngẫu nhiên nội bộ của thuật toán nếu có. Điều kiện không nhìn trước được viết

$$
S_t=\pi(\mathcal H_t,\zeta_t).
$$

Hai hiện thực tương lai có cùng lịch sử $\mathcal H_t$, cùng mô hình dự báo và cùng $\zeta_t$ phải cho cùng quyết định tại $t$. Quyết định không được phụ thuộc vào Task phát sinh sau $t$ hoặc các giá trị giao thông thực thi chưa được quan sát. Việc bộ mô phỏng biết trước các sự kiện để vận hành không làm chúng trở thành thông tin của bộ điều phối.

## 2.8. Đặc điểm bài toán tối ưu hóa động

### 2.8.1. Trạng thái và quyết định tuần tự

Gọi $X_t$ là trạng thái quan sát tại thời điểm quyết định: thời gian hiện tại và horizon, các Task đã phát sinh với trạng thái của chúng, trạng thái nhân viên, tải hiện có và chuyến đang hoạt động. Thông tin cam kết được bộ điều phối lưu cùng lịch sử để bảo vệ quyết định đã gửi. Gọi $\widehat{\mathcal T}_t$ là thông tin dự báo định tuyến được phép truy vấn tại $t$, và $\xi_{t,t'}$ là các diễn biến nhu cầu/giao thông thực thi được bộc lộ trong khoảng từ $t$ đến lần quyết định tiếp theo $t'>t$. Quá trình có dạng

$$
(X_t,\mathcal F_t,\widehat{\mathcal T}_t)
\longrightarrow S_t
\longrightarrow X_{t'}.
$$

Chuyển trạng thái phụ thuộc phần chuyến thực sự được cam kết từ $S_t$ và diễn biến $\xi_{t,t'}$. Không giả định $X_t$ là mô tả Markov đầy đủ của trường giao thông, vì trạng thái quan sát không chứa toàn bộ trạng thái ẩn của thế giới thực thi.

Không thể coi một nghiệm tối ưu đầu ngày là kế hoạch cố định cho cả ngày: các Task mới chưa xuất hiện trong miền thông tin đầu ngày và sai lệch thời gian thực thi làm thay đổi khả năng sẵn sàng của nhân viên. Hệ thống vì vậy xây dựng lại phần chưa cam kết khi tập Task chờ hoặc tập nhân viên rảnh thay đổi. Việc tiến triển sự kiện không đồng nghĩa chạy tối ưu lại ở mọi sự kiện; nếu không có nhân viên rảnh, không có chuyến mới được gửi ngay.

### 2.8.2. Ba lớp thông tin

Thông tin quan sát gồm Task đã phát sinh, tải và trạng thái nhân viên, các thời điểm pickup đã hoàn tất. Thông tin dự báo gồm thời gian đường đi và lịch pickup, về kho, dỡ hàng suy ra từ snapshot cùng tham số phục vụ. Thông tin thực thi gồm thời lượng thực sự đi trên cạnh, các lần đến và hoàn tất phục vụ chỉ được biết khi diễn tiến xảy ra.

Bộ đánh giá được phép dùng kết quả pickup đã quan sát cho các Task quá khứ. Tuy nhiên, nó không dùng thời gian di chuyển thực thi để thay thế ngân sách dự báo của chuyến đã cam kết. Hai quy tắc này cùng bảo đảm mục tiêu dự báo phản ánh lịch sử phục vụ đã biết mà vẫn giữ định nghĩa riêng của chi phí dự báo.

### 2.8.3. Vai trò các phương pháp trong mô hình

LightGBM cung cấp dự báo tốc độ cạnh để xây dựng chi phí $\widehat\tau_e(t)$. Định tuyến A* sử dụng chi phí snapshot để cung cấp $\widehat\tau_{ab}(t)$. Greedy Fleet V2 xây dựng phân công và thứ tự chuyến khả thi; ALNS Online V1 cải thiện phần kế hoạch chưa cam kết trên cùng miền thông tin và bộ đánh giá. Chúng là các phương pháp heuristic hữu hạn ngân sách, không bảo đảm tối ưu toàn cục.

CatBoost trong luồng cảnh báo hiện tại đánh giá nguy cơ trễ dựa trên thông tin dự báo tại lúc chuyến đã được cam kết. Giá trị này không bổ sung thành phần mục tiêu, không sửa tính khả thi, không thay đổi phương án Greedy/ALNS và không cập nhật thành dự báo mới tại thời điểm phát lại dashboard. Vì vậy, mô hình điều phối trong chương này không chứa hạng phạt xác suất trễ từ CatBoost.

Cách phân chia trên đặt cơ sở cho các nội dung phương pháp ở Chương 3: dự báo chi phí, định tuyến, xây dựng và cải thiện phương án, cảnh báo, rồi phối hợp các lớp thông tin trong quá trình động. Chi tiết huấn luyện, toán tử tìm kiếm và cơ chế phần mềm không thuộc mô hình toán học của chương này.

### 2.8.4. Căn cứ triển khai và giới hạn diễn giải

Các quy tắc trong chương được đối chiếu với các nguồn nội bộ sau:

| Nội dung | Căn cứ chính trong repository |
|---|---|
| Task, sức chứa, điểm dừng, chuyến và phục vụ | `simulation/domain.py`, `simulation/scenarios.py`, `config/simulation.json` |
| Miền nghiệm, lịch chuyến, mục tiêu dự báo và cam kết | `simulation/solution.py`, `config/dispatch_contract.json` |
| Xây dựng, cải thiện nghiệm và điều kiện quyết định | `simulation/greedy_fleet.py`, `simulation/alns.py`, `simulation/run_greedy.py` |
| Pickup, thực thi, horizon và KPI | `simulation/engine.py` |
| Mạng đường và snapshot chi phí | `backend/routing/fastest.py`, `backend/routing/service.py`, `config/road.json`, `data/road/metadata.json` |
| Thế giới giao thông thực thi | `simulation/traffic_v2.py`, `config/traffic_v2.json` |
| Vai trò cảnh báo của CatBoost | `backend/app/late_risk.py` |
| Phạm vi kịch bản và tài liệu đối chiếu | `config/dispatch_experiments.json`, `docs/technical_research_review_vi.md` |

Tài liệu review ngày 12/11/2026 còn mô tả Late Risk là đề xuất chưa triển khai. Mã hiện tại đã có bộ chấm điểm CatBoost cho cảnh báo chuyến cam kết; mô tả ở đây theo mã hiện tại, đồng thời giữ đúng phạm vi không tác động bộ tối ưu. Các trạng thái đề xuất trong cấu hình thực nghiệm không được dùng làm bằng chứng rằng mọi thực nghiệm đã chạy hoàn tất.

## Ghi chú cần xác minh trước khi đưa vào báo cáo

- Chưa tìm thấy bản Chương 3 độc lập trong repository tại thời điểm biên soạn. Sự nhất quán của các mục 3.3–3.8 được đối chiếu bằng source code tương ứng; cần kiểm tra lại tên mục và ký hiệu khi ghép với bản Chương 3 chính thức.
- Khi phản biện, cần làm rõ lựa chọn ưu tiên tuyệt đối số Task chưa pickup và việc không tính độ trễ giả định cho Task chưa hoàn tất. Đây là quyết định nghiệp vụ của mô hình, không phải tính chất bắt buộc của mọi bài toán thu gom.
- Điều kiện dự báo dỡ xong trước horizon không bảo đảm hoàn tất thực thi; không được diễn giải mô hình là tối ưu bền vững hoặc có bảo đảm xác suất nếu chưa có phân tích bổ sung.
- Kết quả trong thế giới Traffic V2 và nhu cầu sinh theo seed không tự chứng minh hiệu quả vận hành ngoài thực tế. Phạm vi hiệu lực của cảnh báo CatBoost cũng cần được trình bày theo tập dữ liệu kiểm chứng riêng, không suy ra từ việc đã có mô-đun trong mã nguồn.

