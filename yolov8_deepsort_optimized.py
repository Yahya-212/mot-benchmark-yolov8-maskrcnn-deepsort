
import sys
import time
from pathlib import Path
from collections import deque

import cv2
import numpy as np
import torch

from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from deep_sort_realtime.deep_sort import linear_assignment


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_PATH = "yolov8n.pt"

CONF_THRESHOLD = 0.25
NMS_IOU_THRESHOLD = 0.70
IMAGE_SIZE = 640
MAX_DETECTIONS = 300

MAX_AGE = 60
N_INIT = 3
MAX_IOU_DISTANCE = 0.70
MAX_COSINE_DISTANCE = 0.35
NN_BUDGET = 100

# Ré-identification long-terme (personnes quittant puis revenant dans la scène)
REID_SIMILARITY_THRESHOLD = 0.70   # Seuil de similarité cosinus (70%)
REID_MAX_ARCHIVE_FRAMES = 900      # Durée max de mémorisation en frames (~30 sec)

# Lissage temporel des bounding boxes
SMOOTHING_ALPHA = 0.65

# Nombre maximal de frames pendant lesquelles on affiche une prédiction
# 0 = N'affiche QUE les objets réellement détectés (élimine les prédictions fantômes qui continuent tout droit)
MAX_DISPLAY_MISSES = 0

# Toutes les classes COCO
CLASSES = None


# ============================================================
# 2. UTILITAIRES
# ============================================================

def get_color(track_id):
    """Génère une couleur stable pour chaque ID."""
    rng = np.random.default_rng(int(track_id) * 31)
    return tuple(
        int(c) for c in rng.integers(50, 255, size=3)
    )


def smooth_box(track_id, box, cache):
    """
    Lissage EMA des coordonnées :
    x(t) = alpha * x_current
           + (1-alpha) * x_previous
    """
    box = np.array(box, dtype=np.float32)

    if track_id not in cache:
        cache[track_id] = box
    else:
        previous = cache[track_id]

        cache[track_id] = (
            SMOOTHING_ALPHA * box
            + (1.0 - SMOOTHING_ALPHA) * previous
        )

    return cache[track_id].astype(int)


def clip_box(box, width, height):
    """Maintient les coordonnées dans les limites de l'image."""
    x1, y1, x2, y2 = map(int, box)

    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width - 1))
    y2 = max(0, min(y2, height - 1))

    return x1, y1, x2, y2


# ============================================================
# 3. BANQUE DE MÉMOIRE RE-ID & INITIALISATION DU TRACKER
# ============================================================

class LongTermReIDMemory:
    """
    Banque de mémoire de ré-identification à long terme :
    Maintient les signatures d'apparence des objets ayant quitté la scène
    et leur ré-assigne leur identifiant d'origine à leur réapparition.
    """

    def __init__(self, threshold=0.74, max_archive_frames=900):
        self.threshold = threshold
        self.max_archive_frames = max_archive_frames
        self.memory = {}      # canonical_id -> {'features': deque, 'class': str, 'last_frame': int}
        self.id_mapping = {}  # raw_deepsort_id -> canonical_id

    def match_or_register(self, raw_id, feature, class_name, frame_idx, active_canonical_ids):
        # Si cet identifiant DeepSORT a déjà été résolu
        if raw_id in self.id_mapping:
            return self.id_mapping[raw_id]

        if feature is None or len(self.memory) == 0:
            self.id_mapping[raw_id] = raw_id
            return raw_id

        norm_feat = feature / max(1e-6, np.linalg.norm(feature))
        best_id = None
        best_sim = -1.0

        # Recherche de correspondance parmi les objets actuellement SORTIS de la scène
        for cand_id, data in self.memory.items():
            if cand_id in active_canonical_ids:
                continue  # Cet objet est déjà visible à l'écran

            # Vérification de l'expiration temporelle
            if (frame_idx - data["last_frame"]) > self.max_archive_frames:
                continue

            # Cohérence de classe
            if data["class"] != class_name:
                continue

            # Comparaison cosinus avec la galerie d'embeddings
            for ref_feat in data["features"]:
                sim = float(np.dot(norm_feat, ref_feat))
                if sim > best_sim:
                    best_sim = sim
                    best_id = cand_id

        # Si similarité suffisante -> C'est la même personne qui revient !
        if best_id is not None and best_sim >= self.threshold:
            print(f"[RE-ID] Cible réapparue : Piste #{raw_id} ré-associée à l'ID #{best_id} (Similarité: {best_sim*100:.1f}%)")
            self.id_mapping[raw_id] = best_id
            return best_id

        # Nouvel objet
        self.id_mapping[raw_id] = raw_id
        return raw_id

    def update_feature(self, canonical_id, feature, class_name, frame_idx):
        if canonical_id not in self.memory:
            self.memory[canonical_id] = {
                "features": deque(maxlen=20),
                "class": class_name,
                "last_frame": frame_idx
            }
        self.memory[canonical_id]["last_frame"] = frame_idx
        if feature is not None:
            norm_feat = feature / max(1e-6, np.linalg.norm(feature))
            self.memory[canonical_id]["features"].append(norm_feat)


def robust_gate_cost_matrix(
    kf,
    cost_matrix,
    tracks,
    detections,
    track_indices,
    detection_indices,
    gated_cost=linear_assignment.INFTY_COST,
    only_position=True,
):
    if len(detection_indices) == 0:
        return cost_matrix
    measurements = np.asarray([detections[i].to_xyah() for i in detection_indices])
    gating_threshold_normal = 9.4877
    gating_threshold_occluded = 35.0
    for row, track_idx in enumerate(track_indices):
        track = tracks[track_idx]
        thresh = gating_threshold_occluded if track.time_since_update > 1 else gating_threshold_normal
        gating_distance = kf.gating_distance(track.mean, track.covariance, measurements, only_position=only_position)
        mask = (gating_distance > thresh) & (cost_matrix[row] > 0.32)
        cost_matrix[row, mask] = gated_cost
    return cost_matrix

linear_assignment.gate_cost_matrix = robust_gate_cost_matrix


def create_tracker(use_cuda):
    return DeepSort(
        max_age=MAX_AGE,
        n_init=N_INIT,
        max_iou_distance=MAX_IOU_DISTANCE,
        max_cosine_distance=MAX_COSINE_DISTANCE,
        nn_budget=NN_BUDGET,
        gating_only_position=True,
        embedder="mobilenet",
        embedder_gpu=use_cuda,
        half=use_cuda,
        bgr=True
    )


# ============================================================
# 4. TRAITEMENT VIDEO
# ============================================================

def process_video(video_path, output_path=None):

    # --------------------------------------------------------
    # A. INITIALISATION
    # --------------------------------------------------------

    source = (
        int(video_path)
        if str(video_path).isdigit()
        else video_path
    )

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERREUR] Impossible d'ouvrir : {video_path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fps_input = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps_input) or fps_input <= 0:
        fps_input = 30.0

    out = None

    if output_path:

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        out = cv2.VideoWriter(
            str(output_file),
            fourcc,
            fps_input,
            (width, height)
        )

        if not out.isOpened():
            cap.release()
            raise RuntimeError(
                "Impossible de créer la vidéo de sortie."
            )

    # --------------------------------------------------------
    # B. GPU
    # --------------------------------------------------------

    use_cuda = torch.cuda.is_available()
    device = "cuda:0" if use_cuda else "cpu"

    if use_cuda:
        torch.backends.cudnn.benchmark = True

        print("[GPU]", torch.cuda.get_device_name(0))
    else:
        print("[INFO] GPU indisponible : utilisation CPU.")

    # --------------------------------------------------------
    # C. CHARGEMENT YOLO
    # --------------------------------------------------------

    model = YOLO(MODEL_PATH)
    model.to(device)

    # --------------------------------------------------------
    # D. INITIALISATION DEEPSORT
    # --------------------------------------------------------

    tracker = create_tracker(use_cuda)

    # Banque de mémoire pour la ré-identification à long terme (sorties de scène)
    reid_memory = LongTermReIDMemory(
        threshold=REID_SIMILARITY_THRESHOLD,
        max_archive_frames=REID_MAX_ARCHIVE_FRAMES
    )

    # Cache pour le lissage temporel
    smoothing_cache = {}

    frame_count = 0
    start_time = time.perf_counter()

    fps_display = 0.0

    window_name = "YOLOv8 + DeepSORT Optimized"

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 540)

    print("\n======================================")
    print(" YOLOv8 + DeepSORT OPTIMIZED")
    print(" Device :", device)
    print(" Source :", video_path)
    print("======================================\n")

    # ========================================================
    # 5. BOUCLE PRINCIPALE
    # ========================================================

    try:

        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                break

            frame_count += 1

            frame_start = time.perf_counter()

            # ------------------------------------------------
            # ETAPE 1 : DETECTION YOLO
            # ------------------------------------------------

            results = model.predict(
                source=frame,
                conf=CONF_THRESHOLD,
                iou=NMS_IOU_THRESHOLD,
                imgsz=IMAGE_SIZE,
                max_det=MAX_DETECTIONS,
                classes=CLASSES,
                device=device,
                verbose=False
            )[0]

            detections = []

            # Extraction groupée des résultats
            if results.boxes is not None and len(results.boxes) > 0:

                xyxy = results.boxes.xyxy.cpu().numpy()
                confidences = results.boxes.conf.cpu().numpy()
                class_ids = results.boxes.cls.cpu().numpy().astype(int)

                for box, confidence, class_id in zip(
                    xyxy, confidences, class_ids
                ):

                    x1, y1, x2, y2 = box

                    w = max(0.0, x2 - x1)
                    h = max(0.0, y2 - y1)

                    if w <= 0 or h <= 0:
                        continue

                    class_name = model.names[class_id]

                    detections.append((
                        [
                            float(x1),
                            float(y1),
                            float(w),
                            float(h)
                        ],
                        float(confidence),
                        class_name
                    ))

            # ------------------------------------------------
            # ETAPE 2 : DEEPSORT (avec amortissement cinématique)
            # ------------------------------------------------

            # Amortit la vitesse des pistes non détectées pour éviter les prédictions folles
            for t in tracker.tracker.tracks:
                if t.time_since_update > 0:
                    t.mean[4:6] *= 0.5

            tracks = tracker.update_tracks(
                detections,
                frame=frame
            )

            active_ids = set()
            confirmed_count = 0

            # ------------------------------------------------
            # ETAPE 3 : RE-ID LONG-TERME & AFFICHAGE DES TRACKS
            # ------------------------------------------------

            # Identifiants actuellement visibles pour éviter les conflits
            active_canonical_ids = set()
            for track in tracks:
                if track.is_confirmed() and track.track_id in reid_memory.id_mapping:
                    active_canonical_ids.add(reid_memory.id_mapping[track.track_id])

            for track in tracks:

                if not track.is_confirmed():
                    continue

                raw_id = track.track_id
                feat = track.get_feature()
                class_name = track.get_det_class() or "objet"

                # Ré-identification des personnes revenant après plusieurs secondes
                track_id = reid_memory.match_or_register(
                    raw_id,
                    feat,
                    class_name,
                    frame_count,
                    active_canonical_ids
                )
                active_canonical_ids.add(track_id)
                if track.time_since_update == 0 and feat is not None:
                    reid_memory.update_feature(track_id, feat, class_name, frame_count)

                active_ids.add(track_id)

                # Ancienneté de la dernière détection
                missed = track.time_since_update

                # Afficher également quelques prédictions
                # lorsque l'objet est momentanément occulté.
                if missed > MAX_DISPLAY_MISSES:
                    continue

                ltrb = track.to_ltrb()

                # Lissage des bounding boxes
                smoothed = smooth_box(
                    track_id,
                    ltrb,
                    smoothing_cache
                )

                x1, y1, x2, y2 = clip_box(
                    smoothed,
                    width,
                    height
                )

                if x2 <= x1 or y2 <= y1:
                    continue

                color = get_color(track_id)

                confirmed_count += 1

                # --------------------------------------------
                # Couleur et état du tracking
                # --------------------------------------------

                if missed == 0:

                    status = "TRACKING"
                    box_color = color

                else:

                    status = "PREDICTED"
                    box_color = (0, 165, 255)

                # Bounding box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    box_color,
                    2
                )

                # Label
                label = (
                    f"ID:{track_id} | {class_name} | {status}"
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    box_color,
                    2
                )

            # Nettoyage des caches des pistes supprimées
            for old_id in list(smoothing_cache.keys()):

                if old_id not in active_ids:
                    del smoothing_cache[old_id]

            # ------------------------------------------------
            # ETAPE 4 : FPS ET STATISTIQUES
            # ------------------------------------------------

            elapsed = time.perf_counter() - frame_start

            current_fps = 1.0 / max(elapsed, 1e-6)

            if fps_display == 0:
                fps_display = current_fps
            else:
                fps_display = (
                    0.9 * fps_display
                    + 0.1 * current_fps
                )

            cv2.putText(
                frame,
                f"FPS: {fps_display:.1f}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Detections: {len(detections)}",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Active Tracks: {confirmed_count}",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            # ------------------------------------------------
            # ETAPE 5 : AFFICHAGE ET ENREGISTREMENT
            # ------------------------------------------------

            cv2.imshow(window_name, frame)

            if out is not None:
                out.write(frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] Arrêt demandé.")
                break

    finally:

        # ----------------------------------------------------
        # 6. LIBERATION DES RESSOURCES
        # ----------------------------------------------------

        cap.release()

        if out is not None:
            out.release()

        cv2.destroyAllWindows()

        total_time = time.perf_counter() - start_time

        average_fps = frame_count / max(total_time, 1e-6)

        print("\n======================================")
        print(" FIN DU TRAITEMENT")
        print("======================================")
        print(f"Frames traitées : {frame_count}")
        print(f"Temps total     : {total_time:.2f} s")
        print(f"FPS moyen       : {average_fps:.2f}")

        if output_path:
            print(f"Vidéo enregistrée : {output_path}")


# ============================================================
# 7. POINT D'ENTREE
# ============================================================

if __name__ == "__main__":

    video_input = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Séance 6/videos/traffic_sample.mp4"
    )

    video_output = (
        sys.argv[2]
        if len(sys.argv) > 2
        else "Séance 6/outputs/yolov8_output_traffic.mp4"
    )

    process_video(video_input, video_output)
