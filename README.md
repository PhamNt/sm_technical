# SmartLogistics NYC

.\.venv\Scripts\python.exe -B -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

& "C:\Program Files\nodejs\npm.cmd" --prefix frontend run dev




Luồng đang sử dụng: **LightGBM edge speed → predicted edge travel seconds →
A* fastest path → Greedy Fleet V2 / ALNS Online V1**, chung evaluator
`released-fleet-v1`. A* giữ snapshot trọng số tại departure, heuristic bằng 0;
chưa phải time-dependent shortest path theo thời điểm vào từng cạnh.
Model trip-level ETA Phase 3 chỉ được giữ để tái lập lịch sử, không dùng cho routing.

## Chạy project đã có artifacts

Môi trường đã kiểm tra: Python 3.12, Node.js 24 và npm 11. Cài Python dependencies
bằng `requirements-routing.txt` (bao gồm các requirements/lock trước đó).
Không cần rebuild graph, tải lại dataset hoặc train lại model để xem dashboard.

```powershell
cd D:\SmartLogistics-NYC
python -m venv .venv                         # chỉ khi chưa có .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-routing.txt
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Terminal thứ hai:

```powershell
cd D:\SmartLogistics-NYC\frontend
npm ci
npm run dev
```

Dashboard: `http://127.0.0.1:5173`; API docs: `http://127.0.0.1:8000/docs`.
Chọn scenario/strategy, **Prepare replay**, chờ ready rồi Play hoặc scrub.
Nếu cổng đã được sử dụng, kiểm tra URL trước; server có thể vẫn đang chạy.
Nền OpenStreetMap cần Internet; browser cần WebGL. Backend chỉ replay kết quả
đã xác minh, không chạy optimizer khi người dùng nhấn Prepare.

## Contract và giới hạn thực nghiệm

- Deadline được đo tại **pickup completion ở shop**, không phải unload ở depot.
- U là số Tasks đã release nhưng chưa pickup-completed tại horizon; L là tổng
  pickup lateness của Tasks đã pickup-completed; T là actual travel tới horizon,
  kể cả phần cạnh đang đi. Objective so sánh lexicographic U, rồi L, rồi T.
- Không drain sau 17:00. Hàng onboard và trips truncated được báo riêng;
  pickup-completed không đồng nghĩa depot-delivered.
  Điều này áp dụng cho cả Greedy và ALNS: predicted unload trước horizon không
  bảo đảm actual unload trước horizon khi forecast khác actual execution.
- Planner chỉ thấy Tasks đã release, predicted routing và immutable commitments.
  Không dùng future actual traffic hay unreleased Tasks để tối ưu. Suy nghĩ không
  làm trôi đồng hồ mô phỏng; wall-clock runtime được báo riêng.
- Traffic V2 là môi trường synthetic data-informed, hiệu chỉnh từ Uber temporal
  TRAIN; không phải quan sát giao thông Manhattan thực, không dùng dự báo LightGBM
  làm ground truth. Nhãn Uber chỉ phủ một phần mạng; ngoại suy/OOD vẫn là giới hạn.
- Taxi OD 2016 không phải nhãn edge speed. Uber 2019 và OSM hiện tại khác thời kỳ;
  graph, model, calibration và mapping metadata gốc được giữ nguyên cùng SHA256.
  Xem `ml/artifacts/edge_speed_metadata.json`, `data/uber_movement/phase3d/metadata.json`
  và `data/simulation/traffic_v2/calibration.json` để biết provenance/limitations.
  Model triển khai dùng temporal TRAIN: 78.749 hourly observations trên 536/1.068
  directed edges, ngày 1–7/3/2019. Dự báo toàn bộ mạng không chứng minh độ chính
  xác trên các cạnh/road classes chưa có nhãn hoặc giao thông hiện tại.
- Các case dùng chung demand seeds, workload prefixes và traffic fields có tương
  quan; không coi 300 cặp là 300 mẫu độc lập hoặc khẳng định hiệu quả ngoài đời.

## Tái lập và benchmark khóa tham số

```powershell
.\.venv\Scripts\python.exe -m simulation.validate_final_experiments --verify-only
.\.venv\Scripts\python.exe -m simulation.validate_final_experiments
.\.venv\Scripts\python.exe -m simulation.analyze_final_experiments
.\.venv\Scripts\python.exe -m simulation.replay_final_validation
.\.venv\Scripts\python.exe -m pytest tests cache/test_phase6_final_audit.py -q
```

Runner đọc đúng lưới `config/dispatch_experiments.json`: 4 workloads × 3 deadlines
× 5 demand seeds × 5 traffic seeds. Tối đa hai worker process, checkpoint sau từng
cặp; resume bỏ qua kết quả đã xác minh, lỗi correctness dừng thay vì tự retry/tune.
Lệnh `replay_final_validation` chạy lại ba cặp cố định để đối chiếu operational
digest, ghi riêng tại `replay_validation.json`; không cộng các runs lặp vào 300 cặp.
48 cặp cũ giữ nguyên tại `data/simulation/phase7_multiseed`; output mới nằm ở
`data/simulation/final_validation` (`manifest`, `checkpoint`, `summary`, `analysis`,
`verification`, `pairs.csv`, `pairs/`, `progress/`). Phải giữ nguyên các artifacts
được tham chiếu nếu chuyển máy. Kiểm tra `summary.json` để biết số cặp thực sự
hoàn thành; file config preregistration không được sửa để đánh dấu hoàn thành.

API mặc định chỉ chuyển sang 300 case sau khi bộ final có verification PASS;
nếu chưa có thì tiếp tục phục vụ 48 case đã xác minh. Khởi động lại backend sau
khi hoàn tất final verification và refresh browser để đổi catalog. Wall-clock timings trộn dữ liệu
lịch sử serial với runs hai-worker và shared cache Greedy→ALNS; không dùng chúng
để suy ra controlled speedup. GA/AG cache-order controls lịch sử được giữ riêng.

## Các lệnh xây dựng từng giai đoạn trước

Python 3.12; chỉ road network và routing theo khoảng cách vật lý.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m backend.routing.build
.\.venv\Scripts\python.exe -m pytest -q
```

`config/road.json` cố định bbox Midtown khoảng 3 × 3 km. Build cần Internet,
lưu cache Overpass và giữ mọi thành phần trong `data/road/manhattan.graphml`.
`manhattan_working.graphml` là induced subgraph của SCC lớn nhất, không thêm cạnh.
Hai graph có GeoJSON tương ứng (WGS84, longitude/latitude); `metadata.json`
lưu SHA256, connectivity, tỷ lệ loại bỏ và các tuyến mẫu. Chạy lại build có thể
cập nhật snapshot OSM; giữ các artifact và cache nếu cần tái lập chính xác.
`requirements.txt` liệt kê dependencies trực tiếp; lock ghi phiên bản môi trường đã kiểm thử.

```python
import osmnx as ox
from backend.routing.astar import Router

graph = ox.load_graphml("data/road/manhattan_working.graphml")
router = Router(graph)  # không sửa graph sau khi khởi tạo
source, destination = list(graph)[:2]
route = router.route(source, destination)
print(route.nodes, route.edges, route.distance_m, route.geometry)
```

Lỗi: `networkx.NodeNotFound`, `networkx.NetworkXNoPath`. Tuyến cùng node trả
geometry Point; tuyến có cạnh trả LineString theo hướng di chuyển. Cạnh không
có geometry OSM dùng hai đầu mút; polyline hiện có luôn được giữ.

Road graph quyết định đường hợp lệ; routing Phase 4 dùng LightGBM edge-speed
để tạo thời gian cạnh và A* tối thiểu hóa tổng giây. Greedy/ALNS phân công và
sắp thứ tự; simulation sẽ thực thi và tách predicted ETA
khỏi actual travel time. Taxi 2016 không có nhãn từng cạnh; chưa huấn luyện ML,
và OSM hiện tại không đại diện chính xác mạng đường năm 2016.
Feature dự báo tương lai không được dùng thông tin sau thời điểm khởi hành.
Trip-level model Phase 3 được giữ riêng, không dùng trong routing chính.

Phase 2 dùng duy nhất `data/taxi/raw/train.csv` do người dùng cung cấp, không
download hay sửa raw. Không chạy lại road build cho Phase 2:

```powershell
.\.venv\Scripts\python.exe -m ml.preprocess
.\.venv\Scripts\python.exe -m pytest -q
```

`config/taxi.json` giữ quy tắc cleaning cố định: tọa độ/timestamp hợp lệ,
duration `(0, 14400]` giây, tốc độ đường chim bay tối đa 150 km/h. Giữ cả hai
đầu trong bbox, không lọc thêm theo graph proximity. Đo tới polyline đường
bằng UTM 18N (mét), không snap hoặc sửa graph. Xuất `data/taxi/{train,val,test}.parquet`
và `data/taxi/metadata.json`; raw/Parquet được ignore trong Git.

Chia 70/15/15 theo pickup time, giữ timestamp trùng trong cùng split.
`id`, `pickup_datetime` là audit columns; Phase 3 chỉ lấy các cột trong
`metadata["features"]` và target `trip_duration_seconds`. Feature builder dùng
được tại inference từ tọa độ A/B và thời điểm khởi hành. Không fit preprocessing
hoặc train ở Phase 2. Chỉ train được dùng để fit; validation để chọn model;
test phải giữ nguyên. Time là local NYC wall time, không chuyển UTC.
Quy tắc cleaning loại một số chuyến bất thường thật; thống kê được ghi trong JSON.

Phase 3 cài thêm dependencies qua file riêng, giữ nguyên lock đã hash ở Phase 2:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-eta.txt
.\.venv\Scripts\python.exe -m ml.train_eta
.\.venv\Scripts\python.exe -m pytest -q
```

Train thử 3 cấu hình cố định trong `config/eta.json`, early stopping trên VAL,
chọn Validation MAE rồi evaluate TEST đúng một lượt mỗi phương pháp. Script từ
chối chạy lại nếu đã có `ml/artifacts/eta_metrics.json`. Không fit lại trên TRAIN+VAL.
Model, baseline parameters, metrics và metadata nằm trong `ml/artifacts/`.

```python
from ml.eta import ETAPredictor

predictor = ETAPredictor()  # load một lần, không cần dataset khi predict
eta_seconds = predictor.predict(40.75, -73.99, 40.755, -73.985, "2016-04-04 12:00:00")
batch = predictor.predict_batch([{
    "pickup_latitude": 40.75, "pickup_longitude": -73.99,
    "dropoff_latitude": 40.755, "dropoff_longitude": -73.985,
    "departure_datetime": "2016-04-04T16:00:00Z"
}])
```

Naive datetime được hiểu là giờ New York; aware datetime chuyển sang New York.
Giờ naive bị mơ hồ/không tồn tại do DST bị từ chối; cung cấp offset để xác định
instant. Ngoài bbox bị từ chối; ngoài năm/tháng TRAIN có cảnh báo temporal shift.
Output không hữu hạn gây lỗi; output hữu hạn dưới 1 giây được floor về 1 giây
với cảnh báo khi inference và đếm trong evaluation. Đây là predicted whole-trip
ETA; simulator actual travel time ở Phase 5 phải được định nghĩa độc lập.

Dữ liệu © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright),
ODbL. API tải/lưu graph theo [OSMnx](https://osmnx.readthedocs.io/en/stable/user-reference.html).

Phase 4 chạy API tối thiểu và kiểm tra routing (không train lại model):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-routing.txt
.\.venv\Scripts\python.exe -m backend.routing.locations
.\.venv\Scripts\python.exe -m backend.routing.checks
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

API: `GET /health`, `GET /locations`, `GET /locations/{id}`, `POST /routing/route`.
POST nhận `origin_location_id`, `destination_location_id`, `departure_datetime`.
Python dùng `RoutingService.from_artifacts().route("depot", "shop_01", "2019-03-04 08:00:00")`
từ `backend.routing.service`; `pairwise(ids, departure)` trả ma trận gắn snapshot ID.
Giữ service để tái sử dụng model và tối đa 8 snapshots. Cache theo đúng vector
thời gian (có phút/weekday) và calendar-support flag, không làm tròn tùy tiện theo giờ.
A* dùng h=0 và giữ nguyên trọng số tại thời điểm xuất phát suốt tuyến; chưa phải
time-dependent routing theo thời điểm vào từng cạnh. Scenario labels không phải
tên doanh nghiệp thật. Lỗi location trả 404, datetime 422, no-path 409, inference 503;
không có tốc độ thay thế khi inference thất bại. Kết quả benchmark lưu JSON tại
`data/scenarios/routing_checks.json`.

Dashboard replay dùng FastAPI trên cổng 8000 (lệnh ở trên) và frontend riêng:

```powershell
cd frontend
npm ci
npm run dev
```

Mở `http://127.0.0.1:5173`, chọn scenario/strategy rồi **Prepare replay**.
UI đọc 48 cặp lịch sử đã xác minh; không chạy optimizer. Replay chỉ hiển thị
Tasks đã release tại playhead. Final Results, Comparison và Experiments là
phân tích lịch sử cuối horizon; pickup completion khác depot unload.
Vị trí là nội suy mô phỏng theo đường, không phải GPS; nền OSM cần Internet.

Kiểm tra frontend: `npm run typecheck`, `npm run lint`, `npm test`,
`npm run check:api`, `npm run build`. `npm run preview` phục vụ bản build ở
`http://127.0.0.1:4173`, vẫn cần backend 8000. Schema được kiểm tra với
OpenAPI hiện tại, không sửa tay `frontend/src/api/schema.ts`.
