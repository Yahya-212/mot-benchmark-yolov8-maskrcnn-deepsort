import sys
import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

def get_color(track_id):
    np.random.seed(int(track_id) * 31)
    return tuple(np.random.randint(50, 255, size=3).tolist())

def process_video(video_path, output_path=None):
    # Support webcam (ex: "0") ou fichier vidéo
    source = int(video_path) if str(video_path).isdigit() else video_path
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Erreur: Impossible d'ouvrir la vidéo ou la webcam : {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Chargement du modèle YOLOv8 sur GPU
    use_cuda = torch.cuda.is_available()
    device = "cuda:0" if use_cuda else "cpu"
    model = YOLO("yolov8n.pt")
    model.to(device)

    # Initialisation de DeepSORT optimisé GPU pour temps réel
    tracker = DeepSort(
        max_age=45,
        n_init=3,
        max_iou_distance=0.7,
        max_cosine_distance=0.2,
        nn_budget=100,
        embedder="mobilenet",
        embedder_gpu=use_cuda,
        half=False,
        bgr=True
    )

    print(f"=== YOLOv8 + DeepSORT [Temps Réel] sur {video_path} ({device}) ===")
    print("Appuyez sur 'q' dans la fenêtre vidéo pour quitter.")

    window_name = "YOLOv8 + DeepSORT - Temps Reel"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 540)

    frame_count = 0
    t0 = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        t_frame_start = time.time()

        # 1. Détection avec YOLOv8
        results = model.predict(
            source=frame,
            conf=0.30,
            iou=0.5,
            imgsz=640,
            device=device,
            verbose=False
        )[0] 
        
        detections = []
        for box in results.boxes:
            cls_name = model.names[int(box.cls[0].item())]
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            w, h = max(0, x2 - x1), max(0, y2 - y1)
            detections.append(([float(x1), float(y1), float(w), float(h)], conf, cls_name))

        # 2. Suivi avec DeepSORT
        tracks = tracker.update_tracks(detections, frame=frame)

        # 3. Affichage des pistes confirmées
        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            ltrb = track.to_ltrb()
            x1, y1, x2, y2 = map(int, ltrb)
            cls_name = track.get_det_class() or "objet"
            color = get_color(track_id)

            # Boîte englobante
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label ID + Classe
            label = f"ID: {track_id} | {cls_name}"
            cv2.putText(frame, label, (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Affichage du FPS temps réel sur l'image
        fps_current = 1.0 / max(1e-4, time.time() - t_frame_start)
        cv2.putText(frame, f"YOLOv8 + DeepSORT - FPS: {fps_current:.1f}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Affichage interactif en direct (temps réel)
        cv2.imshow(window_name, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Arrêt demandé par l'utilisateur.")
            break

        if out:
            out.write(frame)

    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()

    total_time = time.time() - t0
    print(f"Fin: {frame_count} trames traitées en {total_time:.2f}s (FPS moyen: {frame_count/max(1e-4, total_time):.2f})")

if __name__ == "__main__":
    video_input = sys.argv[1] if len(sys.argv) > 1 else "Séance 6/videos/vtest.avi"
    video_output = sys.argv[2] if len(sys.argv) > 2 else "Séance 6/outputs/yolov8_output.mp4"
    process_video(video_input, video_output)
