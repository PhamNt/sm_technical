# Biểu đồ thực nghiệm Chương 5

Script chỉ đọc artifact đã có, không chạy mô phỏng hoặc huấn luyện model.
Phụ thuộc: Python 3.10+, Matplotlib (và các phụ thuộc đi kèm).
Môi trường `.venv` của repository đã có Matplotlib.

Chạy tại repository root:

```powershell
.venv\Scripts\python.exe scripts/report_figures/generate_chapter5.py
# Thư mục khác (đường dẫn tương đối được tính từ thư mục chạy lệnh):
.venv\Scripts\python.exe scripts/report_figures/generate_chapter5.py --output-dir reports/figures/chapter5_preview
```

Đầu ra mặc định: `reports/figures/chapter5/`, mỗi tên bên dưới có hai
đuôi `.pdf` và `.png`. Chạy lại sẽ ghi đè đúng các hình do script tạo.
Script trả exit code 1 kèm đường dẫn/field khi thiếu hoặc sai dữ liệu;
đọc và kiểm tra toàn bộ dữ liệu trước khi xuất hình.

| Hình | Tên file | Nguồn và field |
| --- | --- | --- |
| 1 | `fig01_lightgbm_baseline` | `ml/artifacts/edge_speed_metrics.json`: `protocols.{temporal,edge_holdout}.splits.test.{lightgbm,baseline_global_train_median}.speed_mph.mae` |
| 2 | `fig02_edge_length_error` | Cùng artifact: `protocols.temporal.test_groups.{length_le50m,length_gt50_le150m,length_gt150_le300m,length_gt300m}.lightgbm.derived_time_seconds.mae`; số mẫu từ `count` |
| 3 | `fig03_workload_outcomes` | `data/simulation/final_validation/pairs.csv`: `tasks`, `alns_lexicographic_outcome`; tính lại tuple U,L,T và đối chiếu `analysis.json:by_workload.*.win_tie_loss`, `summary.json:outcomes` |
| 4 | `fig04_alns_reductions` | Cùng CSV: tổng các cột `{greedy,alns}_{unserved_tasks,total_lateness_seconds,total_simulated_actual_travel_seconds}`; đối chiếu `analysis.json:operational_totals` |
| 5 | `fig05_calibration` | `data/late_risk/final_validation/metrics.json`: `overall.all_early_warning_offline.early_warning.pooled.{slack_calibrated,group_residual,catboost}.calibration.fixed_bins`; X=`mean_probability`, Y=`late_rate`, số mẫu=`n` |

`ml/artifacts/edge_speed_metadata.json` được đọc để xác nhận `target.unit=mph`.
Baseline là trung vị TRAIN của từng giao thức; Edge holdout là mô hình đánh giá
riêng, không được trộn với Temporal.

## Số liệu đã đối chiếu

- TEST Temporal: 20.274 mẫu; MAE LightGBM 1,904586 mph, baseline 5,200801 mph.
- TEST Edge holdout: 20.217 mẫu; MAE LightGBM 3,147091 mph, baseline 5,085213 mph.
- MAE thời gian cạnh theo bốn nhóm chiều dài: 0,719698; 2,939458;
  12,385757; 14,509527 giây. Tổng số mẫu các nhóm bằng TEST Temporal.
- 300 cặp, 75 cặp mỗi mức tải. Thắng/hòa/thua của ALNS:
  60 Task: 27/31/17; 100 Task: 66/0/9; 140 Task: 74/0/1; 180 Task: 75/0/0.
- Tổng U: Greedy 249, ALNS 29; giảm 88,353414%.
- Tổng L: Greedy 47.424.425,299288 giây, ALNS 30.959.023,257971 giây;
  giảm 34,719244%.
- Tổng T: Greedy 21.837.786,874793 giây, ALNS 20.582.249,822018 giây;
  giảm 5,749379%.
- Calibration: 1.280 quan sát mỗi phương pháp, 10 bin hợp lệ mỗi phương pháp;
  hiện không có bin bị loại. Tổng `n` của các bin được kiểm tra với `n` của series.

Các số trên dùng để đối chiếu; script tính trực tiếp từ artifact, không dùng
các giá trị phần trăm hay MAE ghi trong README để vẽ. Giá trị 300, 75 và U=249/29
là các điều kiện kiểm tra bộ thực nghiệm theo yêu cầu báo cáo.

## Trình bày và LaTeX

Nhãn tiếng Việt dùng DejaVu Sans đi kèm Matplotlib; script kiểm tra các ký tự
tiếng Việt trước khi vẽ. PDF nhúng font TrueType, các cột/đường/chữ là vector;
PNG 300 DPI. Khung hình 6,4 inch, xuất với `bbox_inches="tight"`;
kích thước sau cắt viền xấp xỉ chiều rộng văn bản 15–16 cm.
Màu trầm đi cùng hatch, kiểu nét và ký hiệu giúp phân biệt khi in đen trắng.
Legend nằm phía trên vùng dữ liệu. Ký hiệu calibration rỗng biểu thị bin có
`n < 20`; đây là ngưỡng trình bày, không phải ngưỡng kiểm định thống kê.

```latex
\begin{figure}[htbp]
  \centering
  \includegraphics[width=\linewidth]{reports/figures/chapter5/fig03_workload_outcomes.pdf}
  \caption{So sánh Greedy và ALNS theo mức tải trên 300 cặp thực nghiệm.}
  \label{fig:chapter5-workload}
\end{figure}
```

## Kiểm tra và giới hạn diễn giải

Đã chạy script trên dữ liệu thật và chạy lại để kiểm tra khả năng tái tạo.
Đã kiểm tra 10 file đầu ra, DPI/kích thước PNG, nội dung vector của PDF,
và xem trực tiếp cả 5 hình để kiểm tra nhãn/legend.
Script kiểm tra field bắt buộc, null, NaN/Inf, số âm, số nguyên đếm mẫu,
case trùng, số cặp theo mức tải, kết quả từ điển và tổng U,L,T giữa CSV/JSON.
Bin calibration rỗng hoặc null không được vẽ; số quan sát bị bỏ được in ra console.

- U là Task đã phát hành nhưng chưa hoàn thành pickup tại mốc kết thúc cố định;
  không phải số kiện hàng còn trên xe hay chưa dỡ ở depot.
- L là tổng trễ pickup. T là thời gian di chuyển đã thực thi trong thế giới
  mô phỏng (gồm phần cạnh đang đi tại mốc kết thúc), không phải thời gian dự báo
  của toàn bộ các chặng đã cam kết hoặc thời gian chạy thuật toán.
- Mức giảm được tính từ tổng: `(sum(Greedy)-sum(ALNS))/sum(Greedy)*100`,
  không phải trung bình phần trăm từng cặp. U,L,T là ba thành phần của thứ tự
  ưu tiên từ điển, không phải một hàm mục tiêu tổng có trọng số.
- Các cặp dùng chung tiền tố nhu cầu và thế giới giao thông nên có tương quan;
  kết quả mang tính mô tả, không kèm suy luận độc lập, CI hay kiểm định ý nghĩa.
- Hình 2 đo sai số thời gian từng cạnh suy ra từ tốc độ; không đo ETA toàn tuyến.
- Hình 5 là các điểm tổng hợp theo bin. Đường nối chỉ dẫn mắt, không phải
  dự báo từng quan sát. Bin ít mẫu có tỷ lệ quan sát biến động mạnh. Không
  tái dựng ROC/PR hay khoảng tin cậy từ các điểm này.
- Calibration pooled gồm cả Greedy và ALNS; final validation late-risk chỉ có
  tải 60/100 và thời hạn 30 phút. Kết quả artifact là `MIXED`, không phải
  xác nhận hậu nghiệm một tiêu chuẩn chấp nhận. Mô phỏng Traffic V2 chưa chứng
  minh hiệu quả ngoài thực tế Manhattan.

Không thay đổi artifact, model, mã mô phỏng hay báo cáo hiện có.
