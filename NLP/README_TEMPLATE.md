# NLP template workflow

Mỗi notebook giữ cùng quy trình: sửa cell `CONFIG` ở đầu file → tự đọc CSV/JSONL/YAML → kiểm tra cột → train pretrained baseline → lưu checkpoint → chạy public test → chạy private test.

## Những chỗ cần sửa trước khi chạy

1. `DATA_ROOT`, `TRAIN_PATH`, `PUBLIC_TEST_PATH`, `PRIVATE_TEST_PATH`.
2. `ID_COLUMN`, `TEXT_COLUMN`, `TEXT_PAIR_COLUMN`, `TARGET_COLUMN`.
3. Label mapping nếu bài classification dùng nhãn chuỗi.
4. Cell `EDIT HERE - TASK SPECIFIC` nếu output của đề khác mặc định.

Không sửa tokenizer/model loop trước khi đã in `df.columns`, vài dòng mẫu và kiểm tra một batch tokenization.
