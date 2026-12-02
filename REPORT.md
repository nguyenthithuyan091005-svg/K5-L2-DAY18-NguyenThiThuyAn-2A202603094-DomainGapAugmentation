# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603094
Link fork GitHub: https://github.com/nguyenthithuyan091005-svg/-K5-L2-DAY18-NguyenThiThuyAn-2A202603094-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân MacBook chip Apple M2, train bằng GPU tích hợp qua MPS (ultralytics 8.4.214).

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 103 | 23 | 110 | 12 | 4 | 21 |
| real_train (30 ảnh) | 135 | 15 | 140 | 2 | 8 | 35 |

Tôi xem từng ảnh ở mức phóng to và sửa theo quy tắc của đề. Lỗi nhiều nhất là nhãn sơ bộ của YOLO26x giữ lại rất nhiều xe ở xa nhỏ hơn khoảng 12×12 pixel (diện tích dưới 144 px²), ví dụ các xe 6×6 và 7×6 trong `r016.jpg` và ba xe chỉ cao 4–6 pixel trong `r034.jpg`, nên tôi xóa toàn bộ các box này ở cả hai tập. Ngoài ra có lỗi gán sai: trong `r031.jpg` một biển báo màu xanh bên phải bị gán `car`, nên tôi xóa; trong `r032.jpg` một ô tô tối màu đỗ bên trái bị gán `person`, nên tôi đổi sang `car`; trong tập train, `r045.jpg` có một box `car` phủ lên nắp capo của chính xe quay phim, nên tôi xóa vì lỗi này sẽ dạy model nhận nhầm đầu xe nhà là ô tô. Model cũng bỏ sót người: tôi thêm hai người đi bộ trên vỉa hè trong `r027.jpg` và một người áo trắng bên trái `r053.jpg`. Tôi không gán người đang đạp xe trong `r025.jpg`, `r031.jpg` và `r033.jpg`, đúng quy tắc bỏ người đi xe đạp.

Trường hợp khó quyết định là box số 4 trong `r019.jpg`: box hẹp nằm sát mép phải chiếc SUV màu đen, ở ảnh thu nhỏ trông như một người áo đỏ. Khi phóng to, tôi thấy đó là phần nhìn thấy được của một ô tô khác bị SUV che, cạnh đèn hậu đỏ, nên giữ nhãn `car`. Một ca khó khác là `r029.jpg` có người đứng cạnh xe đạp trên vỉa hè nhưng không ngồi trên xe; tôi giữ nguyên trạng thái không gán vì khó phân biệt người dắt xe với người đi xe ở độ phân giải này.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 54.9

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 40.6 | 65.4 | 15.8 | 75.5 |
| synth_only | 45.1 | 55.9 | 34.3 | 100.0 |

Model `synth_only` đạt 100.0 AP50 trên ảnh mô phỏng nhưng chỉ 45.1 trên ảnh thật, nên domain gap là 54.9 điểm. Recall trên ảnh thật chỉ 35.7% dù precision 88.2%: model hiếm khi báo sai nhưng bỏ sót rất nhiều. Trong `results/synth_only_misses.jpg`, ảnh `r011.jpg` cho thấy chiếc xe tải thùng màu trắng chở hàng giữa đường bị bỏ sót (khung đỏ) trong khi chiếc sedan trắng phía trước được tìm thấy. Ảnh mô phỏng gần như không có xe tải thùng kiểu này, nên model chưa học được hình dạng đó. Ở `r028.jpg`, chiếc bán tải trắng ở rất gần bên phải, bị cắt mép khung hình, và hàng xe đỗ san sát phía sau cũng bị bỏ sót.

Khác biệt rõ nhất giữa hai miền là bố cục cảnh. Ảnh CARLA thường chỉ có một người và một xe trên đường trống, ánh sáng đều, còn ảnh thật có nhiều xe nhỏ đỗ chồng lên nhau, bị che một phần, nằm trong bóng cây và có vệt nước trên kính chắn gió. Điều thú vị là `synth_only` vẫn tìm người tốt hơn `real_only` (34.3 so với 15.8), vì 30 ảnh thật chỉ có 15 người trong khi tập mô phỏng ảnh nào cũng có người.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tất cả các lượt giữ `iterations` 400, `imgsz` 480, `freeze` 10, seed 0 (trừ khi ghi rõ), và mỗi lượt chỉ đổi một yếu tố so với lượt gốc của nó.

**thu1** (giả thuyết: thêm ảnh mô phỏng giúp model thấy nhiều người và xe hơn). Thay đổi so với `real_only`: thêm 200 ảnh synth chọn ngẫu nhiên. Kết quả: AP50 thật tăng từ 40.6 lên 54.3, person tăng từ 15.8 lên 37.6. Quyết định: synth giúp rõ, thử thêm số lượng khác.

**thu2** (giả thuyết: 200 ảnh synth có thể lấn át 30 ảnh thật). Thay đổi: giảm còn 100 ảnh synth. Kết quả: 45.4, thấp hơn thu1 8.9 điểm, chủ yếu do person giảm còn 21.2. Quyết định: giữ 200 làm gốc.

**thu3** (giả thuyết: ảnh thật đều chụp ban ngày khô ráo nên chỉ lấy synth ban ngày sẽ giảm gap). Thay đổi từ thu1: lọc `night: 0`, chọn 200 trong 224 ảnh ban ngày (gồm cả 112 ảnh mưa). Kết quả: 50.4, giảm 3.9 điểm so với thu1. Giả thuyết sai: ảnh đêm và sương có lẽ buộc model học hình dạng thay vì màu sắc, nên bỏ chúng làm mất đa dạng. Quyết định: không lọc theo điều kiện thời tiết.

**thu4** (giả thuyết: 200 tốt hơn 100 thì 400 có thể còn tốt hơn). Thay đổi từ thu1: 400 ảnh synth. Kết quả: 52.7, car tăng nhẹ lên 72.6 nhưng person giảm còn 32.8. Quyết định: thêm synth quá nhiều không giúp, giữ 200.

**thu6** (giả thuyết: lặp ảnh thật giúp model ưu tiên miền thật). Thay đổi từ thu1: `real: 3` (90 lượt ảnh thật). Kết quả: 50.9, giảm 3.4 điểm. Lặp lại 30 ảnh dễ làm model học thuộc chúng. Quyết định: giữ `real: 1`.

**thu5** (augmentation đơn giản; giả thuyết: người và xe trên đường xuất hiện ở cả hai hướng nên lật ngang tăng đa dạng mà không làm sai nhãn). Thay đổi từ thu1: `fliplr: 0.5`. Kết quả: 58.1, tăng 3.8 điểm, person từ 37.6 lên 45.3. Trong `results/thu5_batch.jpg`, các ảnh bị lật như `train-s-03-0004` vẫn giữ box bám sát người và xe, không có box lệch. Ảnh batch cũng cho thấy nhiều ảnh synth có xe buýt CARLA không gán nhãn, đúng quy tắc bỏ xe buýt. Quyết định: dùng thu5 làm gốc cho các lượt sau.

**thu7** (augmentation nâng cao; giả thuyết: đổi phổ màu của ảnh synth theo ảnh thật bằng FDA sẽ thu hẹp gap về màu sắc). Thay đổi từ thu5: `offline` với `copies: 1`, `apply_to: "synth"`, `style: "fda"`, tạo thêm 200 bản sao. Kết quả: 52.8, giảm 5.3 điểm. Trong `results/thu7_augmented.jpg`, các ảnh đêm sau FDA bị loang những mảng tím, xanh và vùng chói lớn trên mặt đường, hoàn toàn không giống ảnh thật. Box vẫn đúng vị trí vì FDA không dịch chuyển vật, nhưng nhiễu màu nhân tạo làm model học sai. Quyết định: bỏ FDA.

**thu8** (augmentation nâng cao; giả thuyết: mosaic ghép bốn ảnh giúp model thấy nhiều vật nhỏ như cảnh đường thật). Thay đổi từ thu5: `mosaic: 1.0`. Kết quả: 50.1, giảm 8.0 điểm, person chỉ còn 29.9. Với 400 bước train, ảnh ghép làm vật nhỏ đi thêm và model chưa kịp học. Quyết định: bỏ mosaic.

**thu9** (augmentation đơn giản; giả thuyết: đổi màu HSV giúp model bớt phụ thuộc màu và độ sáng). Thay đổi từ thu5: `hsv_h: 0.015`, `hsv_s: 0.5`, `hsv_v: 0.4`. Kết quả: 52.3, giảm 5.8 điểm. Quyết định: bỏ.

**thu10** (augmentation nâng cao; giả thuyết: person còn yếu vì 30 ảnh thật chỉ có 15 người, nên dán người và xe cắt từ simulator vào ảnh thật sẽ bổ sung người trên nền thật). Thay đổi từ thu5: `offline` với `copies: 1`, `apply_to: "real"`, `paste_person: 3`, `paste_car: 2`, tạo thêm 30 ảnh. Kết quả: 58.6, tăng 0.5 điểm, car tăng lên 73.1. Trong `results/thu10_augmented.jpg`, người được dán lên vỉa hè hoặc mép đường với cỡ hợp lý, nhưng chiếc xe dán vào ảnh thứ ba hơi nhạt màu so với nền. Quyết định: mức tăng quá nhỏ, cần chạy lại để biết có phải nhiễu không.

**thu11** (giả thuyết: 400 bước có thể chưa đủ). Thay đổi từ thu5: `iterations: 800`. Kết quả: 48.4, giảm 9.7 điểm, person còn 26.1. Model có vẻ khớp quá mức với ảnh synth (AP50 synth vẫn 100) và kém đi trên ảnh thật. Quyết định: giữ 400.

**thu5_seed1 và thu10_seed1** (kiểm tra độ ổn định). Cấu hình giữ nguyên thu5 và thu10, chỉ đổi seed sang 1, nên nhóm 200 ảnh synth được chọn cũng khác. Kết quả: thu5 còn 46.1 (giảm 12.0), thu10 còn 54.0 (giảm 4.6). Tính trung bình hai seed, thu10 đạt 56.3 so với 52.1 của thu5. Quyết định: chọn thu10 vì cao hơn ở cả hai seed và dao động ít hơn.

**thu12, thu13, thu14, thu15, thu16** (thử các tham số train, mỗi lượt đổi một yếu tố so với thu10). thu12 tăng `imgsz` từ 480 lên 640 với giả thuyết ảnh thật có nhiều xe và người nhỏ ở xa nên cần độ phân giải cao hơn: AP50 tăng mạnh lên 67.7 (+9.1), car 81.2 và person 54.2. thu13 dùng `freeze: 22` với giả thuyết giữ nguyên phần lớn model đã học sẵn car/person sẽ tránh khớp quá mức với ảnh synth: 59.9 (+1.3). thu14 dùng `freeze: 0`: 50.5 (−8.1), xác nhận rằng cho model học lại toàn bộ với ít ảnh thật làm hỏng kiến thức có sẵn. thu15 giảm còn 250 bước: 54.5 (−4.1), nên 400 bước là vừa. thu16 chỉ lấy synth có ít nhất một xe (`min_car: 1`, 200 trong 231 ảnh): 50.6 (−8.0), person giảm còn 28.8 vì bỏ mất nhiều ảnh chỉ có người. Quyết định: giữ `imgsz: 640` và thử gộp với `freeze: 22`.

**thu12_seed1, thu17 và thu17_seed1** (gộp và kiểm tra độ ổn định). thu12 chạy lại với seed 1 còn 62.0, trung bình hai seed 64.9, vẫn cao hơn thu10 khoảng 8.6 điểm nên mức tăng của imgsz 640 là thật. thu17 gộp `imgsz: 640` với `freeze: 22`, giả thuyết là ảnh lớn giúp thấy vật nhỏ còn freeze nhiều giúp giữ kiến thức có sẵn, hai tác dụng bổ trợ nhau. Kết quả: 72.8 với seed 0 và 74.2 với seed 1, trung bình 73.5. Chênh giữa hai seed chỉ 1.4 điểm, ổn định hơn nhiều so với các cấu hình 480 (dao động 4.6–12 điểm). Quyết định: chọn thu17 làm cấu hình cuối.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| synth_only | 0+448+0 | 400 | 480 | 10 | 45.1 | 55.9 | 34.3 | 35.7 | 88.2 | 100.0 |
| real_only | 30+0+0 | 400 | 480 | 10 | 40.6 | 65.4 | 15.8 | 54.8 | 70.4 | 75.5 |
| thu17_seed1 | 30+200+30 | 400 | 640 | 22 | 74.2 | 85.2 | 63.2 | 69.8 | 80.0 | 99.8 |
| thu17 | 30+200+30 | 400 | 640 | 22 | 72.8 | 83.6 | 62.1 | 69.8 | 82.2 | 99.8 |
| thu12 | 30+200+30 | 400 | 640 | 10 | 67.7 | 81.2 | 54.2 | 70.6 | 73.0 | 99.8 |
| thu12_seed1 | 30+200+30 | 400 | 640 | 10 | 62.0 | 79.6 | 44.5 | 71.4 | 72.0 | 99.9 |
| thu13 | 30+200+30 | 400 | 480 | 22 | 59.9 | 74.5 | 45.2 | 61.1 | 75.5 | 99.8 |
| thu10 | 30+200+30 | 400 | 480 | 10 | 58.6 | 73.1 | 44.2 | 61.1 | 71.3 | 100.0 |
| thu5 | 30+200+0 | 400 | 480 | 10 | 58.1 | 70.9 | 45.3 | 61.1 | 78.6 | 100.0 |
| thu15 | 30+200+30 | 250 | 480 | 10 | 54.5 | 70.9 | 38.0 | 57.9 | 69.5 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 54.3 | 71.0 | 37.6 | 57.9 | 73.7 | 100.0 |
| thu10_seed1 | 30+200+30 | 400 | 480 | 10 | 54.0 | 70.8 | 37.2 | 61.1 | 73.3 | 99.8 |
| thu7 | 30+200+200 | 400 | 480 | 10 | 52.8 | 70.4 | 35.2 | 59.5 | 72.8 | 100.0 |
| thu4 | 30+400+0 | 400 | 480 | 10 | 52.7 | 72.6 | 32.8 | 54.8 | 74.2 | 100.0 |
| thu9 | 30+200+0 | 400 | 480 | 10 | 52.3 | 71.1 | 33.6 | 60.3 | 71.7 | 100.0 |
| thu6 | 90+200+0 | 400 | 480 | 10 | 50.9 | 68.6 | 33.2 | 59.5 | 72.8 | 100.0 |
| thu16 | 30+200+30 | 400 | 480 | 10 | 50.6 | 72.4 | 28.8 | 60.3 | 72.4 | 98.1 |
| thu14 | 30+200+30 | 400 | 480 | 0 | 50.5 | 66.2 | 34.8 | 53.2 | 69.8 | 100.0 |
| thu3 | 30+200+0 | 400 | 480 | 10 | 50.4 | 70.1 | 30.7 | 55.6 | 76.1 | 100.0 |
| thu8 | 30+200+0 | 400 | 480 | 10 | 50.1 | 70.3 | 29.9 | 57.1 | 74.2 | 100.0 |
| thu11 | 30+200+0 | 800 | 480 | 10 | 48.4 | 70.7 | 26.1 | 56.3 | 74.0 | 100.0 |
| thu5_seed1 | 30+200+0 | 400 | 480 | 10 | 46.1 | 68.1 | 24.2 | 57.1 | 77.4 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 45.4 | 69.5 | 21.2 | 54.8 | 75.8 | 99.8 |

Cấu hình đã chọn: thu17 (30 ảnh thật, 200 ảnh synth chọn ngẫu nhiên, lật ngang `fliplr: 0.5`, 30 bản sao ảnh thật có dán thêm người và xe từ simulator, `imgsz: 640`, `freeze: 22`, 400 bước). Cấu hình này đạt 72.8 AP50 trên 24 ảnh thật, cao hơn `real_only` 32.2 điểm. Với seed 1 nó đạt 74.2, cao hơn `real_only` 33.6 điểm. Lớp person tăng từ 15.8 lên 62.1 và lớp car từ 65.4 lên 83.6. Ba yếu tố đóng góp rõ nhất là thêm 200 ảnh synth, tăng kích thước ảnh lên 640 để thấy vật nhỏ, và giữ đông cứng 22 tầng để không làm mất kiến thức car/person có sẵn khi train trên ít ảnh thật.

Giới hạn lớn nhất là tôi dùng chính 24 ảnh thật này để so và chọn trong hơn 20 lượt thử, nên con số 72.8 có thể lạc quan hơn kết quả trên ảnh mới. Các cấu hình 480 dao động tới 12 điểm chỉ vì đổi seed, lớn hơn nhiều chênh lệch tôi dùng để ra quyết định, nên tôi chạy lại các cấu hình ứng viên với seed 1 và so trung bình hai seed. Dù vậy, hai seed vẫn là ít, và tập này chỉ có 23 người, nên tìm thêm hoặc bỏ sót vài người là AP50 person đổi nhiều điểm. Các kết luận như "lọc synth ban ngày làm giảm 3.9 điểm" chỉ là xu hướng trên một seed; muốn chắc chắn cần tập kiểm tra riêng lớn hơn.
