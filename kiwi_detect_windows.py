from ultralytics import YOLO
import cv2

# Cargar modelo YOLO
model = YOLO("best (3).pt")

# 📷 Forzar backend DirectShow y usar cámara 1
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

# Configurar resolución Logitech C270 (HD)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("❌ No se pudo abrir la cámara Logitech C270")
    exit()

print("🎥 Cámara Logitech activa. Presiona 'q' para salir")

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ No se pudo leer el frame")
        break

    results = model(frame, conf=0.5)
    annotated = results[0].plot()

    cv2.imshow("Detección de Kiwis 🍏🍃", annotated)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
