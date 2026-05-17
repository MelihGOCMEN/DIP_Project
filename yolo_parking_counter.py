import argparse
import copy
import csv
import json
import math
import sys
import time
import pickle
from pathlib import Path


VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle"}
cv2 = None
np = None


def load_cv2():
    global cv2, np
    try:
        import cv2 as cv2_module
        import numpy as np_module
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: opencv-python/numpy. Install dependencies with "
            "`pip install -r requirements.txt` in Python 3.10/3.11 or Google Colab."
        ) from exc

    cv2 = cv2_module
    np = np_module


def parse_args():
    parser = argparse.ArgumentParser(
        description="Count vehicles in an image/video stream with YOLO and estimate parking occupancy."
    )
    parser.add_argument(
        "--source",
        default="parking_lot_mixed.jpg",
        help="Path to an image/video file, webcam index such as 0, or a stream URL.",
    )
    parser.add_argument(
        "--capacity",
        type=int,
        default=43,
        help="Known total parking capacity used to calculate occupancy percentage.",
    )
    parser.add_argument(
        "--model",
        default="yolo11n.pt",
        help="YOLO model checkpoint. Use yolov8n.pt if yolo11n.pt is unavailable.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Ultralytics device, such as cpu, 0, or cuda:0. Leave empty for auto.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.35,
        help="Minimum detection confidence for vehicle boxes.",
    )
    parser.add_argument(
        "--output",
        default="output_yolo_parking.mp4",
        help="Output path for annotated video. Image outputs use the same stem with .jpg.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show the annotated result while processing. Press q to stop.",
    )
    parser.add_argument(
        "--learn-slots",
        action="store_true",
        help="Learn observed parking slots from vehicles that stay stationary in video.",
    )
    parser.add_argument(
        "--stationary-seconds",
        type=float,
        default=5.0,
        help="Minimum visible stationary time before a tracked vehicle is treated as parked.",
    )
    parser.add_argument(
        "--movement-threshold",
        type=float,
        default=0.03,
        help="Maximum normalized movement over the stationary window for parked classification.",
    )
    parser.add_argument(
        "--slot-match-iou",
        type=float,
        default=0.25,
        help="IoU threshold used to match a parked vehicle box to an observed parking slot.",
    )
    parser.add_argument(
        "--slot-match-distance",
        type=float,
        default=90.0,
        help="Pixel distance threshold for matching parked vehicle centers to manual/legacy slot anchors.",
    )
    parser.add_argument(
        "--metrics-csv",
        default=None,
        help="Optional CSV path for frame-level moving/parked/occupancy metrics.",
    )
    parser.add_argument(
        "--slots-json",
        default=None,
        help="Path to polygon parking slots JSON used by editor, OpenCV detection, and hybrid occupancy.",
    )
    parser.add_argument(
        "--edit-slots",
        action="store_true",
        help="Open a first-frame GUI editor for adding/removing 4-point parking slot polygons.",
    )
    parser.add_argument(
        "--editor-mode",
        choices=("polygon", "rect"),
        default="rect",
        help="Slot editor mode. polygon uses 4 clicks; rect uses one click with --slot-width/--slot-height.",
    )
    parser.add_argument(
        "--slot-width",
        type=int,
        default=15,
        help="Rectangle slot width for --editor-mode rect and --import-carparkpos.",
    )
    parser.add_argument(
        "--slot-height",
        type=int,
        default=20,
        help="Rectangle slot height for --editor-mode rect and --import-carparkpos.",
    )
    parser.add_argument(
        "--import-carparkpos",
        default=None,
        help="Import legacy ParkingSpacePicker pickle coordinates into --slots-json.",
    )
    parser.add_argument(
        "--detect-slots-opencv",
        action="store_true",
        help="Generate first-frame OpenCV parking slot candidates and save them to --slots-json.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of video frames to process, useful for quick tests.",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=1,
        help="Process every Nth frame for faster video output.",
    )
    parser.add_argument(
        "--resize-width",
        type=int,
        default=None,
        help="Resize video frames to this width before inference and output.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10,
        help="Print progress every N processed frames.",
    )
    parser.add_argument(
        "--opencv-roi",
        default=None,
        help="Optional OpenCV slot detection ROI as x1,y1,x2,y2 to ignore irrelevant regions.",
    )
    parser.add_argument(
        "--opencv-max-slots",
        type=int,
        default=50,
        help="Maximum number of OpenCV slot candidates to save.",
    )
    return parser.parse_args()


def source_for_opencv(source):
    return int(source) if str(source).isdigit() else source


def is_image_source(source):
    suffix = Path(str(source)).suffix.lower()
    return suffix in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_vehicle_detections(result, model):
    detections = []
    for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        confidence = float(box.conf[0])
        if class_name not in VEHICLE_CLASSES:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        track_id = int(box.id[0]) if box.id is not None else None
        detections.append(
            {
                "class_name": class_name,
                "confidence": confidence,
                "box": (x1, y1, x2, y2),
                "track_id": track_id,
            }
        )
    return detections


def box_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def point_distance(first, second):
    return math.hypot(first[0] - second[0], first[1] - second[1])


def box_iou(first, second):
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_width = max(inter_x2 - inter_x1, 0)
    inter_height = max(inter_y2 - inter_y1, 0)
    inter_area = inter_width * inter_height

    first_area = max(ax2 - ax1, 0) * max(ay2 - ay1, 0)
    second_area = max(bx2 - bx1, 0) * max(by2 - by1, 0)
    union_area = first_area + second_area - inter_area

    return inter_area / union_area if union_area else 0


def bbox_to_polygon(box):
    x1, y1, x2, y2 = map(int, box)
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def polygon_to_bbox(points):
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return (min(xs), min(ys), max(xs), max(ys))


def polygon_area(points):
    return abs(cv2.contourArea(np.array(points, dtype=np.int32)))


def point_in_polygon(point, points):
    contour = np.array(points, dtype=np.int32)
    return cv2.pointPolygonTest(contour, point, False) >= 0


def polygon_iou_bbox(points, box):
    return box_iou(polygon_to_bbox(points), box)


def slot_points(slot):
    if "points" in slot:
        return slot["points"]
    if "box" in slot:
        return bbox_to_polygon(slot["box"])
    raise ValueError(f"Slot {slot.get('id')} has neither points nor box")


def normalize_slots(slots):
    normalized = []
    for index, slot in enumerate(slots, start=1):
        points = slot_points(slot)
        normalized.append(
            {
                "id": int(slot.get("id", index)),
                "points": [[int(x), int(y)] for x, y in points],
                "source": slot.get("source", "manual"),
                "created": slot.get("created"),
                "last_seen": slot.get("last_seen"),
                "track_id": slot.get("track_id"),
            }
        )
    return normalized


def load_slots_json(path):
    if not path or not Path(path).exists():
        return []

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
    if isinstance(data, list):
        return normalize_slots(data)
    return normalize_slots(data.get("slots", []))


def save_slots_json(path, slots):
    if not path:
        raise ValueError("--slots-json is required for saving slots")

    with open(path, "w", encoding="utf-8") as file:
        json.dump({"slots": normalize_slots(slots)}, file, indent=2)


def next_slot_id(slots):
    return max((slot["id"] for slot in slots), default=0) + 1


def rectangle_slot_points(x, y, width, height):
    return [
        [int(x), int(y)],
        [int(x + width), int(y)],
        [int(x + width), int(y + height)],
        [int(x), int(y + height)],
    ]


def import_carparkpos(path, slots, slot_width, slot_height):
    with open(path, "rb") as file:
        positions = pickle.load(file)

    imported = 0
    for x, y in positions:
        points = rectangle_slot_points(x, y, slot_width, slot_height)
        candidate_box = polygon_to_bbox(points)
        overlaps = [
            box_iou(candidate_box, polygon_to_bbox(slot_points(slot))) for slot in slots
        ]
        if overlaps and max(overlaps) >= 0.8:
            continue
        slots.append(
            {
                "id": next_slot_id(slots),
                "points": points,
                "source": "legacy",
            }
        )
        imported += 1
    return imported


def scale_slots(slots, scale):
    if scale == 1:
        return slots

    scaled = []
    for slot in slots:
        new_slot = dict(slot)
        new_slot["points"] = [
            [int(round(x * scale)), int(round(y * scale))]
            for x, y in slot_points(slot)
        ]
        scaled.append(new_slot)
    return scaled


def smooth_box(existing, new_box, alpha=0.25):
    return tuple(int((1 - alpha) * old + alpha * new) for old, new in zip(existing, new_box))


def update_track_states(track_states, detections, frame_index, fps, frame_diagonal, args):
    recent_window = max(int(args.stationary_seconds * fps), 1)

    for detection in detections:
        track_id = detection["track_id"]
        if track_id is None:
            detection["status"] = "moving"
            continue

        state = track_states.setdefault(
            track_id,
            {
                "first_seen": frame_index,
                "last_seen": frame_index,
                "centers": [],
                "boxes": [],
                "status": "moving",
            },
        )
        state["last_seen"] = frame_index
        state["centers"].append(box_center(detection["box"]))
        state["boxes"].append(detection["box"])
        state["centers"] = state["centers"][-recent_window:]
        state["boxes"] = state["boxes"][-recent_window:]

        visible_seconds = (frame_index - state["first_seen"] + 1) / fps
        normalized_movement = 1
        if len(state["centers"]) >= 2 and frame_diagonal:
            start_x, start_y = state["centers"][0]
            end_x, end_y = state["centers"][-1]
            movement = math.hypot(end_x - start_x, end_y - start_y)
            normalized_movement = movement / frame_diagonal

        state["status"] = (
            "parked"
            if visible_seconds >= args.stationary_seconds
            and normalized_movement <= args.movement_threshold
            else "moving"
        )
        detection["status"] = state["status"]

    stale_after = max(int(fps * 10), recent_window * 2)
    stale_ids = [
        track_id
        for track_id, state in track_states.items()
        if frame_index - state["last_seen"] > stale_after
    ]
    for track_id in stale_ids:
        del track_states[track_id]


def update_observed_slots(slots, parked_detections, frame_index, args):
    occupied_slot_ids = set()

    for detection in parked_detections:
        best_slot = None
        best_score = 0
        center = box_center(detection["box"])
        for slot in slots:
            points = slot_points(slot)
            if point_in_polygon(center, points):
                best_slot = slot
                best_score = 3
                break

            iou = polygon_iou_bbox(points, detection["box"])
            if iou > best_score:
                best_score = iou
                best_slot = slot

            if slot.get("source") in {"manual", "legacy"}:
                slot_center = box_center(polygon_to_bbox(points))
                distance = point_distance(center, slot_center)
                if distance <= args.slot_match_distance:
                    distance_score = 2 - (distance / args.slot_match_distance)
                    if distance_score > best_score:
                        best_score = distance_score
                        best_slot = slot

        if best_slot is not None and (
            best_score >= args.slot_match_iou or best_score > 1
        ):
            if best_slot.get("source") == "observed":
                smoothed_box = smooth_box(polygon_to_bbox(slot_points(best_slot)), detection["box"])
                best_slot["points"] = bbox_to_polygon(smoothed_box)
            best_slot["last_seen"] = frame_index
            best_slot["track_id"] = detection["track_id"]
            occupied_slot_ids.add(best_slot["id"])
            detection["slot_id"] = best_slot["id"]
            continue

        slot = {
            "id": next_slot_id(slots),
            "points": bbox_to_polygon(detection["box"]),
            "source": "observed",
            "created": frame_index,
            "last_seen": frame_index,
            "track_id": detection["track_id"],
        }
        slots.append(slot)
        occupied_slot_ids.add(slot["id"])
        detection["slot_id"] = slot["id"]

    return occupied_slot_ids


def draw_overlay(frame, detections, capacity):
    occupied = len(detections)
    empty = max(capacity - occupied, 0)
    occupancy_rate = min((occupied / capacity) * 100, 100) if capacity else 0

    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        label = f"{detection['class_name']} {detection['confidence']:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 80, 255), 2)
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 80, 255),
            2,
        )

    panel_text = [
        f"Detected vehicles: {occupied}",
        f"Capacity: {capacity}",
        f"Estimated empty: {empty}",
        f"Occupancy: {occupancy_rate:.1f}%",
    ]

    cv2.rectangle(frame, (12, 12), (330, 132), (20, 20, 20), -1)
    for index, text in enumerate(panel_text):
        cv2.putText(
            frame,
            text,
            (26, 42 + index * 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

    return frame


def draw_tracking_overlay(frame, detections, slots, occupied_slot_ids):
    moving_count = sum(1 for detection in detections if detection.get("status") == "moving")
    parked_count = sum(1 for detection in detections if detection.get("status") == "parked")
    observed_capacity = len(slots)
    observed_empty = max(observed_capacity - len(occupied_slot_ids), 0)
    occupancy_rate = (
        (len(occupied_slot_ids) / observed_capacity) * 100 if observed_capacity else 0
    )

    for slot in slots:
        points = slot_points(slot)
        x1, y1, _, _ = polygon_to_bbox(points)
        color = (0, 180, 0) if slot["id"] in occupied_slot_ids else (130, 130, 130)
        cv2.polylines(frame, [np.array(points, dtype=np.int32)], True, color, 2)
        cv2.putText(
            frame,
            f"slot {slot['id']} {slot.get('source', '')}",
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        status = detection.get("status", "moving")
        color = (0, 210, 0) if status == "parked" else (0, 140, 255)
        track_label = (
            f"id {detection['track_id']} " if detection.get("track_id") is not None else ""
        )
        label = f"{track_label}{status} {detection['confidence']:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            label,
            (x1, min(y2 + 22, frame.shape[0] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    panel_text = [
        f"Moving vehicles: {moving_count}",
        f"Parked vehicles: {parked_count}",
        f"Observed capacity: {observed_capacity}",
        f"Observed empty: {observed_empty}",
        f"Observed occupancy: {occupancy_rate:.1f}%",
    ]

    cv2.rectangle(frame, (12, 12), (390, 162), (20, 20, 20), -1)
    for index, text in enumerate(panel_text):
        cv2.putText(
            frame,
            text,
            (26, 42 + index * 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

    return frame


def write_metrics_row(writer, frame_index, fps, detections, slots, occupied_slot_ids):
    if writer is None:
        return

    observed_capacity = len(slots)
    observed_occupied = len(occupied_slot_ids)
    observed_empty = max(observed_capacity - observed_occupied, 0)
    occupancy_rate = (
        (observed_occupied / observed_capacity) * 100 if observed_capacity else 0
    )

    writer.writerow(
        {
            "frame": frame_index,
            "time_seconds": round(frame_index / fps, 3),
            "moving_vehicles": sum(
                1 for detection in detections if detection.get("status") == "moving"
            ),
            "parked_vehicles": sum(
                1 for detection in detections if detection.get("status") == "parked"
            ),
            "observed_capacity": observed_capacity,
            "observed_occupied": observed_occupied,
            "observed_empty": observed_empty,
            "observed_occupancy_percent": round(occupancy_rate, 2),
        }
    )


def read_first_frame(source):
    if is_image_source(source):
        frame = cv2.imread(source)
        if frame is None:
            raise FileNotFoundError(f"Could not read image source: {source}")
        return frame

    capture = cv2.VideoCapture(source_for_opencv(source))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open source: {source}")
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise FileNotFoundError(f"Could not read first frame from: {source}")
    return frame


def append_non_overlapping_slots(slots, candidates, iou_threshold=0.45):
    added = 0
    for candidate in candidates:
        candidate_box = polygon_to_bbox(candidate["points"])
        overlaps = [
            box_iou(candidate_box, polygon_to_bbox(slot_points(slot))) for slot in slots
        ]
        if overlaps and max(overlaps) >= iou_threshold:
            continue
        candidate["id"] = next_slot_id(slots)
        slots.append(candidate)
        added += 1
    return added


def parse_roi(roi_text, width, height):
    if not roi_text:
        return (0, 0, width, height)
    parts = [int(value.strip()) for value in roi_text.split(",")]
    if len(parts) != 4:
        raise ValueError("--opencv-roi must be formatted as x1,y1,x2,y2")
    x1, y1, x2, y2 = parts
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    return (x1, y1, x2, y2)


def candidate_quality(frame, points, edges, white_mask):
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    contour = np.array(points, dtype=np.int32)
    cv2.fillPoly(mask, [contour], 255)

    area = max(int(np.count_nonzero(mask)), 1)
    edge_density = cv2.countNonZero(cv2.bitwise_and(edges, edges, mask=mask)) / area
    white_density = cv2.countNonZero(cv2.bitwise_and(white_mask, white_mask, mask=mask)) / area

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mean_h, mean_s, mean_v, _ = cv2.mean(hsv, mask=mask)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean_gray, std_gray = cv2.meanStdDev(gray, mask=mask)
    gray_std = float(std_gray[0][0])

    # Empty asphalt slots have clear white borders but a relatively calm interior.
    # Cars, carts, trees, and text overlays tend to have much denser edges and texture.
    if edge_density > 0.105:
        return False
    if white_density > 0.35:
        return False
    if mean_s > 95 and gray_std > 42:
        return False
    if gray_std > 58:
        return False

    return True


def detect_slots_opencv(frame, args):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(hsv, (0, 0, 155), (180, 70, 255))
    height, width = frame.shape[:2]
    roi_x1, roi_y1, roi_x2, roi_y2 = parse_roi(args.opencv_roi, width, height)
    roi_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(roi_mask, (roi_x1, roi_y1), (roi_x2, roi_y2), 255, -1)
    white_mask = cv2.bitwise_and(white_mask, roi_mask)

    edges = cv2.Canny(blurred, 60, 160)
    edges = cv2.bitwise_and(edges, white_mask)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=45,
        minLineLength=45,
        maxLineGap=8,
    )
    if lines is None:
        return []

    segments = []
    for line in lines[:, 0]:
        x1, y1, x2, y2 = map(float, line)
        if not (
            roi_x1 <= x1 <= roi_x2
            and roi_y1 <= y1 <= roi_y2
            and roi_x1 <= x2 <= roi_x2
            and roi_y1 <= y2 <= roi_y2
        ):
            continue
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 45 or length > 210:
            continue
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180
        # Ignore near-horizontal long lane markings and text overlays.
        if angle < 12 or angle > 168:
            continue
        segments.append(
            {
                "p1": np.array([x1, y1]),
                "p2": np.array([x2, y2]),
                "angle": angle,
                "length": length,
            }
        )

    segments = sorted(segments, key=lambda item: item["length"], reverse=True)[:120]
    candidates = []

    for index, first in enumerate(segments):
        for second in segments[index + 1 :]:
            angle_diff = abs(first["angle"] - second["angle"])
            angle_diff = min(angle_diff, 180 - angle_diff)
            if angle_diff > 12:
                continue

            angle = math.radians((first["angle"] + second["angle"]) / 2)
            direction = np.array([math.cos(angle), math.sin(angle)])
            normal = np.array([-direction[1], direction[0]])

            first_points = [first["p1"], first["p2"]]
            second_points = [second["p1"], second["p2"]]
            first_projection = [float(np.dot(point, direction)) for point in first_points]
            second_projection = [float(np.dot(point, direction)) for point in second_points]
            start = max(min(first_projection), min(second_projection))
            end = min(max(first_projection), max(second_projection))
            overlap = end - start
            if overlap < 45 or overlap > 210:
                continue

            first_distance = float(np.dot((first["p1"] + first["p2"]) / 2, normal))
            second_distance = float(np.dot((second["p1"] + second["p2"]) / 2, normal))
            distance = abs(first_distance - second_distance)
            if distance < 38 or distance > 145:
                continue

            d1, d2 = sorted([first_distance, second_distance])
            raw_points = [
                direction * start + normal * d1,
                direction * end + normal * d1,
                direction * end + normal * d2,
                direction * start + normal * d2,
            ]
            points = []
            for point in raw_points:
                x = int(max(0, min(width - 1, round(point[0]))))
                y = int(max(0, min(height - 1, round(point[1]))))
                points.append([x, y])

            area = polygon_area(points)
            if area < 1800 or area > 32000:
                continue
            candidate_box = polygon_to_bbox(points)
            box_width = max(candidate_box[2] - candidate_box[0], 1)
            box_height = max(candidate_box[3] - candidate_box[1], 1)
            aspect = max(box_width / box_height, box_height / box_width)
            if aspect > 4.8:
                continue
            if not candidate_quality(frame, points, edges, white_mask):
                continue

            if any(
                box_iou(candidate_box, polygon_to_bbox(slot["points"])) > 0.38
                for slot in candidates
            ):
                continue

            candidates.append(
                {
                    "id": len(candidates) + 1,
                    "points": points,
                    "source": "opencv",
                }
            )
            if len(candidates) >= args.opencv_max_slots:
                return candidates

    return candidates


def editor_buttons(frame_width):
    labels = ["Undo", "Save", "Clear", "Quit"]
    buttons = {}
    x = 12
    for label in labels:
        width = 92
        buttons[label.lower()] = (x, 12, x + width, 48)
        x += width + 10
    return buttons


def draw_button(canvas, rect, label, enabled=True):
    x1, y1, x2, y2 = rect
    fill = (45, 45, 45) if enabled else (25, 25, 25)
    border = (220, 220, 220) if enabled else (90, 90, 90)
    text = (255, 255, 255) if enabled else (130, 130, 130)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), fill, -1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), border, 1)
    cv2.putText(
        canvas,
        label,
        (x1 + 12, y1 + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        text,
        2,
    )


def clicked_button(buttons, x, y):
    for name, (x1, y1, x2, y2) in buttons.items():
        if x1 <= x <= x2 and y1 <= y <= y2:
            return name
    return None


def draw_slot_editor_frame(frame, slots, current_points, undo_available, editor_mode):
    canvas = frame.copy()
    buttons = editor_buttons(frame.shape[1])
    draw_button(canvas, buttons["undo"], "Undo", undo_available)
    draw_button(canvas, buttons["save"], "Save", True)
    draw_button(canvas, buttons["clear"], "Clear", bool(current_points))
    draw_button(canvas, buttons["quit"], "Quit", True)

    for slot in slots:
        points = slot_points(slot)
        color = (0, 255, 0) if slot.get("source") == "manual" else (255, 180, 0)
        if slot.get("source") == "observed":
            color = (180, 180, 180)
        cv2.polylines(canvas, [np.array(points, dtype=np.int32)], True, color, 2)
        x1, y1, _, _ = polygon_to_bbox(points)
        cv2.putText(
            canvas,
            f"slot {slot['id']} {slot.get('source', '')}",
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    for point in current_points:
        cv2.circle(canvas, tuple(point), 5, (0, 120, 255), -1)
    if len(current_points) >= 2:
        cv2.polylines(
            canvas,
            [np.array(current_points, dtype=np.int32)],
            False,
            (0, 120, 255),
            2,
        )

    if editor_mode == "rect":
        help_text = (
            "Rect mode | Left click: add fixed slot | Right click: delete slot | "
            "Ctrl+Z/z/u: undo | s: save | q: quit"
        )
    else:
        help_text = (
            f"Point {len(current_points)}/4 | Left click: add point | 4 points: new slot | "
            "Right click: delete slot | Ctrl+Z/z/u: undo | s: save | c: clear | q: quit"
        )
    cv2.rectangle(
        canvas,
        (10, frame.shape[0] - 38),
        (min(frame.shape[1] - 10, 1260), frame.shape[0] - 8),
        (20, 20, 20),
        -1,
    )
    cv2.putText(
        canvas,
        help_text,
        (20, frame.shape[0] - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
    )
    return canvas


def edit_slots(frame, slots, slots_json, args):
    current_points = []
    undo_stack = []
    should_quit = False
    window_name = "Parking Slot Editor"

    def push_undo():
        undo_stack.append((copy.deepcopy(slots), copy.deepcopy(current_points)))
        if len(undo_stack) > 80:
            undo_stack.pop(0)

    def undo():
        nonlocal current_points, slots
        if not undo_stack:
            return
        slots, current_points = undo_stack.pop()

    def save():
        save_slots_json(slots_json, slots)
        print(f"Saved slots: {slots_json}")

    def clear_current_points():
        nonlocal current_points
        if current_points:
            push_undo()
            current_points = []

    def quit_editor():
        nonlocal should_quit
        should_quit = True

    def handle_button(name):
        if name == "undo":
            undo()
        elif name == "save":
            save()
        elif name == "clear":
            clear_current_points()
        elif name == "quit":
            quit_editor()

    def mouse_callback(event, x, y, flags, param):
        nonlocal current_points, slots
        if event == cv2.EVENT_LBUTTONDOWN:
            button = clicked_button(editor_buttons(frame.shape[1]), x, y)
            if button:
                handle_button(button)
                return

            push_undo()
            if args.editor_mode == "rect":
                slots.append(
                    {
                        "id": next_slot_id(slots),
                        "points": rectangle_slot_points(
                            x, y, args.slot_width, args.slot_height
                        ),
                        "source": "manual",
                    }
                )
                current_points = []
                return

            current_points.append([x, y])
            if len(current_points) == 4:
                slots.append(
                    {
                        "id": next_slot_id(slots),
                        "points": [point[:] for point in current_points],
                        "source": "manual",
                    }
                )
                # Start the next polygon from a clean state; do not continue drawing
                # from the fourth point of the slot that was just completed.
                current_points = []
        elif event == cv2.EVENT_RBUTTONDOWN:
            for index, slot in enumerate(slots):
                if point_in_polygon((x, y), slot_points(slot)):
                    push_undo()
                    slots.pop(index)
                    break

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, mouse_callback)
    while not should_quit:
        cv2.imshow(
            window_name,
            draw_slot_editor_frame(
                frame, slots, current_points, bool(undo_stack), args.editor_mode
            ),
        )
        key = cv2.waitKey(20)
        normalized_key = key & 0xFF
        if key == ord("s"):
            save()
        elif normalized_key in {ord("z"), ord("u"), 26}:
            undo()
        elif normalized_key == ord("c"):
            clear_current_points()
        elif normalized_key == ord("q"):
            break
    cv2.destroyWindow(window_name)
    return slots


def process_image(model, args):
    frame = cv2.imread(args.source)
    if frame is None:
        raise FileNotFoundError(f"Could not read image source: {args.source}")

    result = model.predict(
        frame, conf=args.confidence, device=args.device, verbose=False
    )[0]
    detections = get_vehicle_detections(result, model)
    annotated = draw_overlay(frame, detections, args.capacity)

    output_path = Path(args.output).with_suffix(".jpg")
    cv2.imwrite(str(output_path), annotated)
    print(f"Saved annotated image: {output_path}")
    print(f"Detected vehicles: {len(detections)} / Capacity: {args.capacity}")

    if args.show:
        cv2.imshow("YOLO Parking Counter", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def resize_frame(frame, resize_width):
    if not resize_width or frame.shape[1] <= resize_width:
        return frame
    scale = resize_width / frame.shape[1]
    height = int(frame.shape[0] * scale)
    return cv2.resize(frame, (resize_width, height), interpolation=cv2.INTER_AREA)


def format_duration(seconds):
    if seconds is None or math.isinf(seconds):
        return "--:--"
    seconds = max(int(seconds), 0)
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{sec:02d}"
    return f"{minutes:02d}:{sec:02d}"


def print_progress(processed_frames, total_frames, start_time, args, final=False):
    if args.progress_every <= 0 and not final:
        return
    if not final and processed_frames % args.progress_every != 0:
        return

    elapsed = time.time() - start_time
    fps = processed_frames / elapsed if elapsed > 0 else 0
    if total_frames:
        percent = min(processed_frames / total_frames, 1)
        filled = int(percent * 28)
        bar = "#" * filled + "-" * (28 - filled)
        eta = (total_frames - processed_frames) / fps if fps > 0 else None
        message = (
            f"\r[{bar}] {processed_frames}/{total_frames} "
            f"({percent * 100:5.1f}%) {fps:4.1f} fps ETA {format_duration(eta)}"
        )
    else:
        message = f"\rProcessed {processed_frames} frames ({fps:4.1f} fps)"

    print(message, end="\n" if final else "", flush=True)


def process_video(model, args):
    capture = cv2.VideoCapture(source_for_opencv(args.source))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video source: {args.source}")

    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25
    source_total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    frame_step = max(args.frame_step, 1)
    total_frames = math.ceil(source_total_frames / frame_step) if source_total_frames else 0
    if args.max_frames is not None:
        total_frames = min(total_frames or args.max_frames, args.max_frames)

    if args.resize_width and source_width > args.resize_width:
        resize_scale = args.resize_width / source_width
        width = args.resize_width
        height = int(source_height * resize_scale)
    else:
        resize_scale = 1
        width = source_width
        height = source_height
    output_fps = fps / frame_step

    output_path = Path(args.output)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, output_fps, (width, height))
    frame_diagonal = math.hypot(width, height)
    track_states = {}
    slots = scale_slots(load_slots_json(args.slots_json), resize_scale)

    csv_file = None
    metrics_writer = None
    if args.metrics_csv:
        csv_file = open(args.metrics_csv, "w", newline="", encoding="utf-8")
        metrics_writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "frame",
                "time_seconds",
                "moving_vehicles",
                "parked_vehicles",
                "observed_capacity",
                "observed_occupied",
                "observed_empty",
                "observed_occupancy_percent",
            ],
        )
        metrics_writer.writeheader()

    source_frame_index = 0
    processed_frames = 0
    start_time = time.time()
    print(
        f"Processing {args.source}: "
        f"{total_frames or 'unknown'} output frames, step={frame_step}, "
        f"source_fps={fps:.2f}, output_fps={output_fps:.2f}, "
        f"size={width}x{height}",
        flush=True,
    )
    try:
        while True:
            if args.max_frames is not None and processed_frames >= args.max_frames:
                break

            ok, frame = capture.read()
            if not ok:
                break

            if source_frame_index % frame_step != 0:
                source_frame_index += 1
                continue

            frame = resize_frame(frame, args.resize_width)

            if args.learn_slots:
                result = model.track(
                    frame,
                    conf=args.confidence,
                    device=args.device,
                    persist=True,
                    verbose=False,
                )[0]
                detections = get_vehicle_detections(result, model)
                update_track_states(
                    track_states, detections, processed_frames, output_fps, frame_diagonal, args
                )
                parked_detections = [
                    detection
                    for detection in detections
                    if detection.get("status") == "parked"
                ]
                occupied_slot_ids = update_observed_slots(
                    slots, parked_detections, processed_frames, args
                )
                annotated = draw_tracking_overlay(
                    frame, detections, slots, occupied_slot_ids
                )
                write_metrics_row(
                    metrics_writer,
                    processed_frames,
                    output_fps,
                    detections,
                    slots,
                    occupied_slot_ids,
                )
            else:
                result = model.predict(
                    frame, conf=args.confidence, device=args.device, verbose=False
                )[0]
                detections = get_vehicle_detections(result, model)
                annotated = draw_overlay(frame, detections, args.capacity)

            writer.write(annotated)

            if args.show:
                cv2.imshow("YOLO Parking Counter", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            processed_frames += 1
            source_frame_index += 1
            print_progress(processed_frames, total_frames, start_time, args)
    finally:
        if csv_file is not None:
            csv_file.close()

    capture.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    print_progress(processed_frames, total_frames, start_time, args, final=True)
    print(f"Processed frames: {processed_frames}")
    print(f"Saved annotated video: {output_path}")
    if args.metrics_csv:
        print(f"Saved metrics CSV: {args.metrics_csv}")


def main():
    args = parse_args()
    if args.capacity <= 0:
        raise ValueError("--capacity must be greater than 0")

    load_cv2()

    if args.edit_slots or args.detect_slots_opencv or args.import_carparkpos:
        if not args.slots_json:
            raise ValueError(
                "--slots-json is required with --edit-slots, "
                "--detect-slots-opencv, or --import-carparkpos"
            )

        frame = read_first_frame(args.source)
        slots = load_slots_json(args.slots_json)
        if args.import_carparkpos:
            imported = import_carparkpos(
                args.import_carparkpos, slots, args.slot_width, args.slot_height
            )
            save_slots_json(args.slots_json, slots)
            print(
                f"Imported {imported} legacy slots "
                f"({len(slots)} total): {args.slots_json}"
            )

        if args.detect_slots_opencv:
            candidates = detect_slots_opencv(frame, args)
            added = append_non_overlapping_slots(slots, candidates)
            save_slots_json(args.slots_json, slots)
            print(
                f"Saved {added} new OpenCV slot candidates "
                f"({len(slots)} total): {args.slots_json}"
            )

        if args.edit_slots:
            edit_slots(frame, slots, args.slots_json, args)
        return

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: ultralytics. Install dependencies with "
            "`pip install -r requirements.txt` in Python 3.10/3.11 or Google Colab."
        ) from exc

    model = YOLO(args.model)

    if is_image_source(args.source):
        process_image(model, args)
    else:
        process_video(model, args)


if __name__ == "__main__":
    main()
