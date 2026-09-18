import base64
import io
import json
import time
from email import policy
from email.parser import BytesParser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "content" / "runs" / "detect" / "train" / "weights" / "best.pt"
PORT = 8000

model = YOLO(str(MODEL_PATH))


class ParkSightHandler(SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/predict":
            self.send_error(404, "Endpoint not found")
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            request_body = self.rfile.read(content_length)
            message = BytesParser(policy=policy.default).parsebytes(
                b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\n\r\n" + request_body
            )
            image_part = next(
                (
                    part
                    for part in message.iter_attachments()
                    if part.get_content_disposition() == "form-data" and part.get_param("name", header="Content-Disposition") == "image"
                ),
                None,
            )
            if image_part is None:
                self.send_json({"error": "Không tìm thấy file ảnh."}, 400)
                return

            image_bytes = image_part.get_payload(decode=True)
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            started_at = time.perf_counter()
            results = model.predict(image, conf=0.25, verbose=False)
            elapsed_ms = round((time.perf_counter() - started_at) * 1000, 1)
            result = results[0]

            cars = 0
            free_slots = 0
            for box in result.boxes:
                class_id = int(box.cls[0])
                class_name = str(model.names[class_id]).lower()
                if class_name == "car":
                    cars += 1
                elif class_name == "freeslot":
                    free_slots += 1

            annotated = result.plot()
            annotated_image = Image.fromarray(annotated[:, :, ::-1])
            image_buffer = io.BytesIO()
            annotated_image.save(image_buffer, format="JPEG", quality=90)
            annotated_data = base64.b64encode(image_buffer.getvalue()).decode("ascii")

            self.send_json(
                {
                    "cars": cars,
                    "freeSlots": free_slots,
                    "totalObjects": len(result.boxes),
                    "inferenceTime": f"{elapsed_ms} ms",
                    "fileName": image_part.get_filename() or "uploaded-image",
                    "annotatedImage": f"data:image/jpeg;base64,{annotated_data}",
                }
            )
        except Exception as error:
            self.send_json({"error": f"Không thể phân tích ảnh: {error}"}, 500)

    def send_json(self, payload, status=200):
        response = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(response)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(response)


if __name__ == "__main__":
    print(f"ParkSight đang chạy tại http://localhost:{PORT}")
    print("Mở địa chỉ trên bằng trình duyệt, không mở index.html trực tiếp.")
    ThreadingHTTPServer(("127.0.0.1", PORT), ParkSightHandler).serve_forever()
