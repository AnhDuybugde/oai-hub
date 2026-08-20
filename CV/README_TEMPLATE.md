# CV template workflow

Mỗi notebook giữ cùng quy trình: sửa cell `CONFIG` ở đầu file → kiểm tra bảng dữ liệu → train baseline → lưu checkpoint → chạy public test → chạy private test.

## Những chỗ cần sửa trước khi chạy

1. `DATA_ROOT`, `TRAIN_PATH`, `PUBLIC_TEST_PATH`, `PRIVATE_TEST_PATH`.
2. Thư mục ảnh tương ứng nếu autodiscovery không tìm đúng.
3. `CLASS_TO_ID`/schema cột nếu đề dùng tên khác.
4. Cell `EDIT HERE - TASK SPECIFIC` nếu format annotation hoặc submission khác.

Không sửa training loop/checkpoint trước khi đã kiểm tra schema và một batch dữ liệu.
