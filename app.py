import streamlit as st
from ultralytics import YOLO
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import cv2
import numpy as np
import json
import os
from database_handler import save_detection_to_db
# =========================
# НАЛАШТУВАННЯ СТОРІНКИ
# =========================
st.set_page_config(
    page_title="Automated Military Equipment Detection",
    layout="centered"
)

st.title("🔍 Виявлення та аналіз військової техніки")
st.write(
    "Застосунок використовує **кастомну YOLOv8** для детекції військової техніки "
    "та **ResNet-50** для оцінки її стану (destroyed / intact)."
)

# =========================
# DEVICE
# =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# 1. YOLOv8 (КАСТОМНА)
# =========================
@st.cache_resource
def load_yolo():
    model_path = "runs/detect/military_training/weights/best.pt"

    if not os.path.exists(model_path):
        st.error("❌ Кастомна YOLO модель не знайдена")
        st.stop()

    return YOLO(model_path)

yolo_model = load_yolo()
yolo_class_names = yolo_model.names  # {0: 'military_vehicle'}

# =========================
# 2. RESNET-50 (STATE_DICT)
# =========================
@st.cache_resource
def load_classifier():
    weights_path = "models/best_model_resnet50_weights.pth"
    classes_path = "models/classes.json"

    if not os.path.exists(weights_path):
        st.error("❌ Файл з вагами ResNet не знайдено")
        st.stop()

    with open(classes_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    num_classes = len(class_names)

    # 🔹 Створюємо архітектуру
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    # 🔹 Завантажуємо ВАГИ
    state_dict = torch.load(weights_path, map_location=DEVICE)
    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    return model, class_names

classifier, class_names = load_classifier()

# =========================
# 3. TRANSFORMS
# =========================
inference_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================
# 4. ЗАВАНТАЖЕННЯ ЗОБРАЖЕННЯ
# =========================
uploaded_file = st.file_uploader(
    "📤 Завантажте зображення",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img_bgr is None:
        st.error("❌ Не вдалося зчитати зображення.")
        st.stop()

    # Зменшення великого зображення
    max_size = 1024
    h, w = img_bgr.shape[:2]
    if max(h, w) > max_size:
        scale = max_size / max(h, w)
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # =========================
    # 5. YOLO DETECTION
    # =========================
    results = yolo_model(
        img_rgb,
        conf=0.20,
        iou=0.45,
        verbose=False
    )

    detected_objects = []
    img_draw = img_bgr.copy()

    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:
            cls_id = int(box.cls[0])
            det_conf = float(box.conf[0])

            class_name = yolo_class_names[cls_id]  # military_vehicle

            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())

            # Фільтр шуму
            if (x2 - x1) < 40 or (y2 - y1) < 40:
                continue

            # =========================
            # 6. RESNET CLASSIFICATION
            # =========================
            crop_rgb = img_rgb[y1:y2, x1:x2]
            crop_pil = Image.fromarray(crop_rgb)

            input_tensor = inference_transforms(crop_pil)
            input_tensor = input_tensor.unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                outputs = classifier(input_tensor)
                probs = torch.softmax(outputs, dim=1)
                cls_conf, idx = torch.max(probs, 1)

            status_label = class_names[idx.item()]
            status_conf = cls_conf.item()

            if uploaded_file is not None:
                save_detection_to_db(uploaded_file.name, class_name, status_label, status_conf)

            detected_objects.append({
                "object": class_name,
                "status": status_label,
                "status_confidence": round(status_conf, 3),
                "detection_confidence": round(det_conf, 3)
            })

            # =========================
            # 7. ВІЗУАЛІЗАЦІЯ
            # =========================
            if "destroy" in status_label.lower() or "damage" in status_label.lower():
                color = (0, 0, 255)
                thickness = 3
            else:
                color = (0, 200, 0)
                thickness = 2

            label_text = f"{class_name} | {status_label} ({status_conf:.2f})"

            cv2.rectangle(img_draw, (x1, y1), (x2, y2), color, thickness)
            cv2.putText(
                img_draw,
                label_text,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    # =========================
    # 8. ВИВІД РЕЗУЛЬТАТІВ
    # =========================
    if len(detected_objects) == 0:
        st.info("ℹ️ Військова техніка не виявлена.")
    else:
        st.success(f"✅ Виявлено об’єктів: {len(detected_objects)}")

        st.image(
            img_draw,
            channels="BGR",
            use_column_width=True,
            caption="Результати детекції та класифікації"
        )

        st.subheader("📊 Деталі:")
        st.json(detected_objects)

        st.markdown(
            """
            **Пояснення:**  
            Кастомна YOLOv8 використовується для локалізації військової техніки.  
            ResNet-50 аналізує візуальні пошкодження корпусу та конструктивних елементів
            для визначення стану об’єкта.
            """
        )
