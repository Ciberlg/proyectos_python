
#pip install opencv-contrib-python
import cv2
from deepface import DeepFace
emociones_es = {
    "angry": "Enojado",
    "disgust": "Disgustado",
    "fear": "Miedo",
    "happy": "Feliz",
    "sad": "Triste",
    "surprise": "Sorprendido",
    "neutral": "Neutral"
}
cam = cv2.VideoCapture(0)

while True:
    ret, frame = cam.read()
    if not ret:
        break

    try:
        resultado = DeepFace.analyze(img_path=frame, actions=['emotion'],
            detector_backend='opencv', enforce_detection=False)
        if isinstance(resultado, list):
            for rostro in resultado:
                emocion = rostro['dominant_emotion']
                emocion_es = emociones_es.get(emocion, emocion)
                region = rostro['region']
                for rostro in resultado:
                    emocion = rostro['dominant_emotion']
                    emocion_es = emociones_es.get(emocion, emocion)
                    region = rostro['region']
                    x = region['x']
                    y = region['y']
                    w = region['w']
                    h = region['h']
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(frame, "Emocion: " + emocion_es, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    except Exception as e:
        print("Error:", e)

    cv2.imshow("Reconocimiento de emociones", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cam.release()
cv2.destroyAllWindows()