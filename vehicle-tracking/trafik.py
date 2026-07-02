import cv2
import math
import json

vid = cv2.VideoCapture("highway.mp4")

fps = vid.get(cv2.CAP_PROP_FPS)

results = {
    "cars": [],
    "motorcycles": [],
    "summary": {
        "cars": 0,
        "motorcycles": 0
    }
}

# Tweak background subtractor to be less sensitive to minor smoke/haze changes
fgbg = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=40, detectShadows=False)

car_count = 0
motorcycle_count = 0
next_id = 0

# Track structure: { track_id: {"centroid": (cx, cy), "frames_lost": int, "type": str} }
tracks = {}
counted_ids = set()

# Adjusted counting line position (raised slightly to prevent frame-edge cutoff issues)
line_y = 450 

while True:
    ret, frame = vid.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    h_frame, w_frame, _ = frame.shape

    # --- 1. REGION OF INTEREST (ROI) ---
    # Masking out the right side (where houses and smoke are) and the top horizon
    roi = frame.copy()
    roi[0:150, :] = 0        # Remove top horizon
    roi[:, 480:w_frame] = 0  # Remove smoky right side area

    # Draw the counting line
    cv2.line(frame, (0, line_y), (w_frame, line_y), (255, 0, 0), 2)

    # --- 2. MORPHOLOGY ---
    mask = fgbg.apply(roi)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    current_detections = []

    for contour in contours:
        area = cv2.contourArea(contour)
        # Filters out remaining small smoke patches
        if area < 400: 
            continue

        x, y, w, h = cv2.boundingRect(contour)
        cx = x + w // 2
        cy = y + h // 2

        # Dynamically determine class based on size
        label = "Moto" if area < 1200 else "Car"
        current_detections.append((cx, cy, x, y, w, h, label))

    # --- 3. ADVANCED TRACKING LOGIC ---
    updated_tracks = {}
    
    # Try to match current detections to existing tracks
    for detection in current_detections:
        cx, cy, x, y, w, h, label = detection
        matched_id = None
        min_distance = 60  # Search radius pixel threshold

        for track_id, track_data in tracks.items():
            old_cx, old_cy = track_data["centroid"]
            distance = math.sqrt((cx - old_cx) ** 2 + (cy - old_cy) ** 2)

            if distance < min_distance:
                min_distance = distance
                matched_id = track_id

        # If no match found, create a new ID
        if matched_id is None:
            matched_id = next_id
            next_id += 1

        # Calculate tracking history (to watch line crossing)
        prev_y = tracks[matched_id]["centroid"][1] if matched_id in tracks else cy

        # Update track tracking info
        updated_tracks[matched_id] = {
            "centroid": (cx, cy),
            "frames_lost": 0,
            "type": label,
            "prev_y": prev_y,
            "bbox": (x, y, w, h)
        }

    # Keep track of objects that disappeared for up to 5 frames to prevent ID recycling
    for track_id, track_data in tracks.items():
        if track_id not in updated_tracks and track_data["frames_lost"] < 8:
            track_data["frames_lost"] += 1
            updated_tracks[track_id] = track_data

    tracks = updated_tracks

    # --- 4. DRAW & COUNT LOGIC ---
    for track_id, track_data in tracks.items():
        if track_data["frames_lost"] > 0:
            continue  # Don't draw if currently missing

        cx, cy = track_data["centroid"]
        prev_y = track_data.get("prev_y", cy)
        x, y, w, h = track_data["bbox"]
        label = track_data["type"]

        color = (0, 255, 0) if label == "Moto" else (0, 0, 255)

        # Draw visualizations
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, f"{label} ID:{track_id}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv2.circle(frame, (cx, cy), 4, (255, 255, 0), -1)

        # True line crossing logic (checks if vehicle crossed the line in either direction)
        if track_id not in counted_ids:
            if (prev_y <= line_y and cy > line_y) or (prev_y >= line_y and cy < line_y):

                counted_ids.add(track_id)

                # Current time in the video
                frame_number = vid.get(cv2.CAP_PROP_POS_FRAMES)
                timestamp = frame_number / fps

                event = {
                    "id": track_id,
                    "time_seconds": round(timestamp, 2),
                    "frame": int(frame_number),
                    "position": {
                        "x": cx,
                        "y": cy
                    }
                }

                if label == "Moto":
                    motorcycle_count += 1
                    results["motorcycles"].append(event)
                else:
                    car_count += 1
                    results["cars"].append(event)

    # Overlay HUD
    cv2.putText(frame, f"Cars: {car_count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(frame, f"Motorcycles: {motorcycle_count}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Highway Live Tracking", frame)
    
    if cv2.waitKey(15) & 0xFF == ord('q'):
        break


results["summary"]["cars"] = car_count
results["summary"]["motorcycles"] = motorcycle_count

with open("vehicle_counts.json", "w") as f:
    json.dump(results, f, indent=4)

print("JSON file saved as vehicle_counts.json")

vid.release()
cv2.destroyAllWindows()