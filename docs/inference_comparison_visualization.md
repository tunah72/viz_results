# Hướng dẫn tạo Inference Comparison Figure

Script chính: `build_inference_comparison.py`  
Cấu hình: `configs/inference_comparison.json`

## 1. Chạy cấu hình hiện tại

```bash
micromamba run -n a2m python build_inference_comparison.py \
  --config configs/inference_comparison.json \
  --output-dir outputs/inference_comparison_paper
```

Output gồm `comparison_MEAD.png`, `comparison_HDTF.png`,
`comparison_combined.png`, `manifest.csv`, `scan_report.json` và
`selection.json`.

## 2. `name` và `display_name`

```json
{
  "name": "diff2lip",
  "display_name": "Diff2Lip",
  "roots": {
    "MEAD": "/path/to/diff2lip/MEAD",
    "HDTF": "/path/to/diff2lip/HDTF"
  }
}
```

- `name` là internal ID được các khóa cấu hình khác tham chiếu.
- `display_name` là nhãn in trên figure.

Nếu chỉ đổi tên trong paper, **chỉ sửa `display_name`**. Đây là cách an toàn
nhất và không cần đổi khóa khác.

## 3. Đổi internal model ID

Khi đổi `models[].name`, phải thay cùng ID tại:

1. `visualization_order`.
2. `full_face_models` nếu model thuộc full-face.
3. `cropped_face_models` nếu model cần khung đỏ.
4. `ours_model` nếu đây là model của bài báo.

Ví dụ đổi internal ID `Ours` thành `Tunah` nhưng vẫn in nhãn `Ours`:

```json
"ours_model": "Tunah"
```

```json
{"name": "Tunah", "display_name": "Ours", "roots": { ... }}
```

Đồng thời thay `Ours` bằng `Tunah` trong `visualization_order` và
`full_face_models`.

`visualization_order` phải chứa mỗi `models[].name` đúng một lần. Script sẽ
dừng nếu danh sách thiếu, thừa, lặp hoặc chứa ID không tồn tại.

## 4. Thêm model

1. Thêm object vào `models` với `name`, `display_name` và root cho mọi dataset.
2. Thêm `name` vào `visualization_order` tại vị trí mong muốn.
3. Thêm vào `full_face_models` hoặc `cropped_face_models` nếu phù hợp.
4. Bảo đảm filename `.mp4` khớp với Ground truth.
5. Chạy scan-only trước khi render:

```bash
micromamba run -n a2m python build_inference_comparison.py \
  --config configs/inference_comparison.json \
  --output-dir outputs/inference_comparison_scan \
  --scan-only
```

Kiểm tra `manifest.csv` và `scan_report.json`. Sample chỉ hợp lệ khi
`all_models_available=True`.

## 5. Xóa model

Xóa ID khỏi `models`, `visualization_order` và nhóm full/cropped tương ứng.
Nếu xóa model đang được `ours_model` tham chiếu, phải chọn ID thay thế. Sau đó
chạy `--scan-only` và xác nhận manifest không còn model cũ.

## 6. Thứ tự và khung model

```json
"ours_model": "Ours",
"cropped_face_models": ["latentsync", "diff2lip", "talklip"],
"visualization_order": [
  "Ours", "AniPortrait", "V-Express", "Hallo", "MEMO",
  "Echomimic", "latentsync", "diff2lip", "talklip"
]
```

- `Ground truth` luôn được chèn ở đầu.
- Model do `ours_model` trỏ tới có khung `#00FF82`.
- Model trong `cropped_face_models` có khung đỏ.
- `full_face_models` lưu phân nhóm do người dùng cung cấp; script không tự động
  phân loại full/cropped.

## 7. Đường dẫn dữ liệu

Ground-truth root nằm trong `domains`; output root của model nằm trong
`models[].roots`. Nên sửa đường dẫn trong JSON, không hard-code đường dẫn mới
vào Python. Video được ghép theo filename `.mp4`, không theo thứ tự file.

## 8. Sample và frame

`selected_samples` chốt filename; `selected_timestamps` chốt thời điểm theo
giây. Số timestamp của mỗi dataset phải bằng `frames_per_domain`.

Có thể override filename tạm thời:

```bash
micromamba run -n a2m python build_inference_comparison.py \
  --sample-mead sample_mead.mp4 \
  --sample-hdtf sample_hdtf.mp4 \
  --output-dir outputs/inference_comparison_trial
```

CLI chỉ override sample; timestamp vẫn lấy từ config. Với sample mới, hãy cập
nhật timestamp hoặc tạo config trial riêng.

## 9. Layout paper

- `cell_size`: kích thước frame.
- `label_width`: chiều rộng cột method.
- `title_height`: chiều cao header.
- `divider_width`: khoảng tách dataset.
- `title_font_size`, `label_font_size`, `small_font_size`: cỡ chữ.
- `output_dpi`: DPI metadata của PNG.
- `frames_per_domain`: số frame mỗi dataset.

Nếu đổi `frames_per_domain`, phải cập nhật `selected_timestamps`.

## 10. Mouth contour hiện tại

Style nằm trong `draw_mouth_overlay()`:

- Hai vòng kín MediaPipe outer/inner mouth.
- Periodic centripetal Catmull-Rom, 24 mẫu mỗi segment.
- Signed-distance-field ở supersampling `8x`.
- Độ dày `1 px`.
- Outer/inner cùng màu `#00FFFF`.

Tên, order, root, sample, timestamp và layout nên sửa trong JSON. Chỉ sửa
Python khi cần thay đổi thuật toán/style rendering.

## 11. Quy trình khuyến nghị

1. Tạo bản sao config khi thử nghiệm.
2. Sửa config và kiểm tra JSON:

   ```bash
   python3 -m json.tool configs/inference_comparison.json >/dev/null
   ```

3. Chạy `--scan-only` và đọc report.
4. Render vào output directory mới.
5. Kiểm tra row order, sample, timestamp, khung và contour ở kích thước paper.
6. Chỉ ghi đè output chính sau khi trial đã đúng.

## 12. Lỗi thường gặp

- `visualization_order must contain every configured model exactly once`:
  order thiếu, thừa hoặc lặp ID.
- `Unknown ours_model`: `ours_model` không trùng `models[].name`.
- `Unknown cropped-face models`: cropped list chứa ID đã đổi hoặc xóa.
- `Requested sample is incomplete`: thiếu output của ít nhất một model.
- `Expected N timestamps`: số timestamp không bằng `frames_per_domain`.
- Video `missing`: kiểm tra root và filename `.mp4`.
