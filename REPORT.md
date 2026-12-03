# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** Em sử dụng `yolo26n.pt` với trọng số pretrained trên COCO. Các vòng huấn luyện sử dụng cùng cấu hình 50 epochs, kích thước ảnh 640, batch size 8, freeze 23, optimizer AdamW và training seed 19.

- **Số ảnh test và số box theo từng lớp:** Bộ test gồm 30 ảnh với tổng cộng 95 bounding box, trong đó có 70 car, 14 truck và 11 pedestrian. Em chốt bộ test trước khi huấn luyện và giữ nguyên trong suốt các vòng để đảm bảo tính nhất quán khi so sánh kết quả.

- **Cách em chọn 20 ảnh vòng 0 và lý do:** Em sử dụng công cụ khởi tạo danh sách 20 ảnh từ pool, tuân theo điều kiện khoảng cách thời gian giữa các ảnh trong cùng đoạn ghi. Mục đích là hạn chế ảnh trùng lặp và tạo tập dữ liệu ban đầu có các tình huống giao thông khác nhau để model học trước khi thực hiện active learning.

- **Quy ước em tự thêm khi gán nhãn:** Em không bổ sung quy ước riêng ngoài guideline. Đối với phương tiện bị cây cối hoặc phương tiện khác che khuất, em chỉ gán phần nhìn thấy nếu vẫn nhận diện được lớp và chiều cao box đạt tối thiểu 16 px. Các phương tiện đứng yên vẫn được gán nhãn. Em không gán xe buýt, xe máy và xe đạp vì không thuộc phạm vi ba lớp của bài lab.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng IoU 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.602 | 0.724 | 0.747 | 0.736 | 0.826 | 0.121 | 0.860 |
| round0 | 20 | 0.647 | 0.804 | 0.779 | 0.791 | 0.899 | 0.278 | 0.763 |
| round1 | 35 | 0.674 | 0.821 | 0.821 | 0.821 | 0.910 | 0.323 | 0.790 |
| round2 | 50 | 0.696 | 0.833 | 0.789 | 0.811 | 0.884 | 0.296 | 0.909 |

Qua quá trình thực nghiệm, em nhận thấy mAP50 tăng liên tục từ 0.602 ở baseline lên 0.647 ở round0, 0.674 ở round1 và đạt 0.696 ở round2. Tổng mức cải thiện là 9,4 điểm phần trăm, tương đương khoảng 15,6% so với baseline.

Round2 đạt mAP50 và Precision cao nhất, trong khi round1 đạt Recall và F1 cao nhất. Điều này cho thấy việc bổ sung dữ liệu giúp cải thiện kết quả tổng thể nhưng không đảm bảo tất cả các chỉ số đều tăng qua từng vòng.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 51 / 1 / 0 / 8 / 8 | `d19_093.jpg`: uncertainty 0.8938, có 7 box dự đoán ở ngưỡng confidence 0.05. Các box car và truck chồng lấn ở mép trái ảnh, có thể khiến model gặp khó khăn khi phân biệt lớp và xác định ranh giới vật thể. |
| round2 | 15/15 | 34 / 3 / 0 / 4 / 5 | `d19_238.jpg`: uncertainty 0.7900, có 11 box dự đoán ở ngưỡng confidence 0.05. Một số box gợi ý nằm sát mép ảnh hoặc có kích thước nhỏ, có thể khiến model thiếu chắc chắn khi phát hiện. |

Ở round1, sau khi kiểm tra và chỉnh sửa nhãn, em thu được 60 box, gồm 56 car, 1 truck và 3 pedestrian.

Ở round2, tổng số box sau khi kiểm tra là 41, gồm 35 car, 1 truck và 5 pedestrian.

Qua hai vòng active learning, em đã duyệt đầy đủ 30/30 ảnh, giữ nguyên 85 box, chỉnh sửa 4 box, bổ sung 12 box và xóa 13 box không phù hợp. Việc kiểm tra thủ công giúp em loại bỏ các dự đoán thừa và bổ sung những vật thể bị bỏ sót trước khi đưa dữ liệu trở lại quá trình huấn luyện.

Ngoài ra, ở round2, hai ảnh `d19_039.jpg` và `d19_048.jpg` được chọn dù model không sinh box dự đoán ở ngưỡng confidence 0.05. Cả hai có điểm uncertainty 0.5000. Qua đó, em nhận thấy quy trình lựa chọn ảnh không chỉ tập trung vào các dự đoán thiếu chắc chắn mà còn xem xét những ảnh model không phát hiện được vật thể.

## 4. Phân tích

### So sánh model sau train với baseline COCO

Sau ba vòng huấn luyện với tổng cộng 50 ảnh, em thu được mAP50 tăng từ 60,2% lên 69,6%. Precision tăng từ 72,4% lên 83,3%, Recall tăng từ 74,7% lên 78,9% và F1 tăng từ 73,6% lên 81,1%.

AP50 của car tăng từ 82,6% lên 88,4%, truck tăng từ 12,1% lên 29,6% và pedestrian tăng từ 86,0% lên 90,9%.

### Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?

Em nhận thấy truck là lớp có mức cải thiện lớn nhất so với baseline, tăng 17,5 điểm phần trăm. Tuy nhiên, đây vẫn là lớp có kết quả thấp nhất, với AP50 cuối cùng chỉ đạt 29,6%.

Theo em, một nguyên nhân có thể đến từ sự mất cân bằng dữ liệu giữa các lớp. Trong 101 box được bổ sung từ round1 và round2, có 91 car, 2 truck và 8 pedestrian. Số lượng truck tương đối ít khiến model có ít cơ hội học thêm đặc trưng của lớp này.

Pedestrian có sự cải thiện đáng kể ở vòng cuối, tăng từ 79,0% lên 90,9%. Ngược lại, car và truck giảm lần lượt 2,6 và 2,7 điểm phần trăm so với round1. Điều này cho thấy khả năng phát hiện của từng lớp có thể thay đổi khác nhau khi bổ sung dữ liệu.

Kết quả đánh giá round2:

| Class | Ground Truth | TP | FP | FN |
|---|---:|---:|---:|---:|
| car | 70 | 64 | 14 | 6 |
| truck | 14 | 3 | 1 | 11 |
| pedestrian | 11 | 8 | 0 | 3 |
| Tổng | 95 | 75 | 15 | 20 |

Tại ngưỡng đánh giá, truck có Recall chỉ đạt 21,43%, với 11/14 vật thể bị bỏ sót. Đây là hạn chế lớn nhất mà em cần tập trung phân tích và cải thiện.

### Lỗi theo ID ảnh

**Lỗi bỏ sót (False Negative):** Trong kết quả round1, ảnh `d19_035.jpg` có một box car trong bộ nhãn test tại tọa độ `(186, 150, 204, 166)`, nhưng không có dự đoán tương ứng trong `test_predictions.csv` ở ngưỡng confidence 0.25.

Box có chiều cao 16 px, đúng bằng ngưỡng kích thước tối thiểu của guideline. Em đưa ra giả thuyết rằng kích thước vật thể nhỏ khiến model khó nhận diện hoặc confidence thấp hơn ngưỡng đánh giá.

**Lỗi nhận nhầm (False Positive):** Trong ảnh `d19_280.jpg` ở round1, model dự đoán một box car với confidence 0.9175, trong khi box tương ứng trong nhãn test thuộc lớp truck. Hai box có IoU xấp xỉ 0.942.

Em nhận thấy sai lệch chủ yếu nằm ở lớp dự đoán so với ground truth thay vì vị trí bounding box. Nguyên nhân có thể là model chưa phân biệt tốt đặc trưng giữa car và truck do số lượng mẫu truck còn hạn chế. Trường hợp này cần được đối chiếu trực quan để xác nhận chất lượng nhãn test.

Ở round2, model có tổng cộng 15 FP và 20 FN. Riêng pedestrian không có FP tại ngưỡng đánh giá nhưng vẫn bỏ sót 3 vật thể.

### Ảnh model chọn khác gì so với ảnh em tự chọn ở vòng 0?

Ở round0, em sử dụng danh sách 20 ảnh được khởi tạo trước khi có kết quả huấn luyện. Mục đích chủ yếu là xây dựng tập dữ liệu ban đầu và hạn chế sự trùng lặp giữa các ảnh.

Ở round1 và round2, model lựa chọn ảnh dựa trên độ bất định của dự đoán, đồng thời áp dụng điều kiện lọc ảnh gần trùng lặp. Những box có confidence gần 0.5 có độ bất định cao và được ưu tiên trong quá trình tính điểm ảnh.

Em nhận thấy phương pháp này giúp tập trung công sức kiểm tra nhãn vào những mẫu khó thay vì phải gán toàn bộ dữ liệu trong pool. Tuy nhiên, uncertainty sampling không trực tiếp đảm bảo sự cân bằng giữa các lớp. Kết quả thực tế cho thấy car vẫn chiếm phần lớn số box được bổ sung.

## 5. Giới hạn

### Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách em diễn giải kết quả như thế nào?

Theo em, bộ test chỉ gồm 30 ảnh từ ba đoạn ghi nên chưa đủ đa dạng để đại diện cho toàn bộ điều kiện giao thông thực tế. Các ảnh từ cùng một đoạn ghi có thể tương đồng về môi trường, góc nhìn, ánh sáng và loại phương tiện.

Sự mất cân bằng giữa các lớp cũng ảnh hưởng đến độ ổn định của phép đo, đặc biệt là truck chỉ có 14 box và pedestrian có 11 box. Một số ít dự đoán sai cũng có thể tạo ra thay đổi đáng kể trong các chỉ số.

Mặc dù mAP50 tăng qua từng vòng, em chưa thể khẳng định active learning hiệu quả hơn phương pháp chọn ảnh ngẫu nhiên vì chưa có thí nghiệm đối chứng sử dụng cùng số lượng ảnh và cấu hình huấn luyện. Kết quả hiện tại chỉ phản ánh hiệu quả trên bộ test cố định của bài lab.

### Em dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?

Em dừng ở round2 sau khi hoàn thành đầy đủ ba vòng huấn luyện theo yêu cầu của bài lab, với tổng cộng 50 ảnh train và 30 ảnh test. Model cuối cùng đạt mAP50 69,6%, Precision 83,3%, Recall 78,9% và F1-score 81,1%.

Nếu có thêm hai giờ, em sẽ tiếp tục round3 với danh sách ảnh do model lựa chọn, kiểm tra kỹ các mẫu truck và pedestrian, đồng thời phân tích sâu hơn những trường hợp nhận nhầm giữa car và truck.

Em cũng muốn thực hiện một thí nghiệm đối chứng với phương pháp chọn ảnh ngẫu nhiên, sử dụng cùng số lượng ảnh, weight khởi tạo và cấu hình training để đánh giá hiệu quả của uncertainty sampling một cách khách quan hơn. Thí nghiệm bổ sung sẽ được lưu riêng và không thay đổi bộ test đã chốt.

**Kết luận:** Qua bài lab Day 19, em hiểu rõ hơn cách xây dựng một quy trình active learning kết hợp giữa huấn luyện model, lựa chọn dữ liệu và kiểm tra nhãn thủ công. Kết quả thực nghiệm cho thấy mAP50 tăng từ 60,2% lên 69,6% sau ba vòng huấn luyện. Đồng thời, em nhận thấy chất lượng nhãn, sự cân bằng dữ liệu và tính đại diện của bộ test đóng vai trò quan trọng trong quá trình phát triển và đánh giá model.