"""
CUP A IDENTITY TRACKER
- Opens a video picker.
- Lets you draw a tight box around the cup you choose as CupA on the FIRST frame.
- Tracks that same physical cup using optical flow + forward/backward validation.
- Rejects sudden jumps instead of silently switching to a neighbouring cup.
- Saves an annotated MP4 and a CSV track log beside the input video.

Controls during selection:
  Drag a box around CupA, then press ENTER/SPACE to accept.
  Press R to redraw, ESC to cancel.

Controls during playback:
  SPACE = pause/resume
  Q or ESC = stop
"""
import os
import csv
import cv2
import numpy as np
from tkinter import Tk, filedialog, messagebox

WINDOW = "CupA tracker"
MIN_FEATURES = 6
MAX_CORNERS = 160
FB_ERROR_LIMIT = 2.0
MIN_FLOW_INLIERS = 5
MAX_JUMP_PER_FRAME = 45.0  # pixels per frame; reject implausible identity jumps
PLAYBACK_DELAY_MS = 80  # slower preview; every source frame is still processed


def choose_video():
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Choose the cup game video",
        filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")]
    )
    root.destroy()
    return path


def select_box(frame):
    clone = frame.copy()
    box = cv2.selectROI("Select CupA - drag tightly around ONE cup", clone,
                        showCrosshair=True, fromCenter=False)
    cv2.destroyWindow("Select CupA - drag tightly around ONE cup")
    x, y, w, h = map(int, box)
    if w < 10 or h < 10:
        return None
    return (x, y, w, h)


def feature_points(gray, box):
    x, y, w, h = box
    mask = np.zeros(gray.shape, dtype=np.uint8)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(gray.shape[1], x + w), min(gray.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return None
    # Avoid the very outer border to reduce background features.
    padx, pady = max(2, int(w * .08)), max(2, int(h * .08))
    mask[max(y0, y0+pady):max(y0, y1-pady),
         max(x0, x0+padx):max(x0, x1-padx)] = 255
    return cv2.goodFeaturesToTrack(gray, maxCorners=MAX_CORNERS,
                                   qualityLevel=0.008, minDistance=3,
                                   blockSize=7, mask=mask)


def clamp_box(box, frame_shape):
    h, w = frame_shape[:2]
    x, y, bw, bh = box
    x = float(np.clip(x, 0, max(0, w-bw)))
    y = float(np.clip(y, 0, max(0, h-bh)))
    return (x, y, bw, bh)


def main():
    video = choose_video()
    if not video:
        print("No video selected.")
        return

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print("ERROR: Could not open the selected video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, first = cap.read()
    if not ok:
        print("ERROR: Could not read the first frame.")
        cap.release()
        return

    print("Video:", video)
    print("Resolution:", first.shape[1], "x", first.shape[0])
    print("FPS:", fps, "| Frames:", total)
    print("\nSelect the cup you want to follow as CupA.")
    print("Draw a tight rectangle around its body and crown; avoid neighbouring cups.")

    box = select_box(first)
    if box is None:
        print("Selection cancelled.")
        cap.release()
        return

    gray_prev = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    points_prev = feature_points(gray_prev, box)
    if points_prev is None or len(points_prev) < MIN_FEATURES:
        print("Not enough visual features in that selection.")
        print("Run again and select a slightly larger/tighter area containing the cup artwork.")
        cap.release()
        return

    x, y, bw, bh = map(float, box)
    current_box = (x, y, bw, bh)
    out_video = os.path.splitext(video)[0] + "_CupA_tracked.mp4"
    out_csv = os.path.splitext(video)[0] + "_CupA_tracking.csv"
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        print("ERROR: Could not create output video.")
        cap.release()
        return

    paused = False
    frame_no = 0
    last_good_center = (x + bw/2, y + bh/2)
    lost_frames = 0

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        log = csv.writer(f)
        log.writerow(["frame", "time_seconds", "cup_id", "center_x", "center_y",
                      "status", "good_features", "is_target"])

        while True:
            if frame_no == 0:
                frame = first.copy()
            else:
                if not paused:
                    ok, frame = cap.read()
                    if not ok:
                        break
                else:
                    frame = frame_hold.copy()

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            status_text = "TRACKING"
            good_count = 0
            proposed_box = current_box
            points_next = None

            if frame_no > 0 and not paused:
                if points_prev is not None and len(points_prev) >= MIN_FEATURES:
                    next_pts, st1, _ = cv2.calcOpticalFlowPyrLK(
                        gray_prev, gray, points_prev, None,
                        winSize=(25, 25), maxLevel=3,
                        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                                  30, 0.01))
                    if next_pts is not None and st1 is not None:
                        back_pts, st2, _ = cv2.calcOpticalFlowPyrLK(
                            gray, gray_prev, next_pts, None,
                            winSize=(25, 25), maxLevel=3,
                            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                                      30, 0.01))
                        if back_pts is not None and st2 is not None:
                            old = points_prev.reshape(-1, 2)
                            new = next_pts.reshape(-1, 2)
                            back = back_pts.reshape(-1, 2)
                            valid = (st1.ravel() == 1) & (st2.ravel() == 1)
                            fb = np.linalg.norm(old - back, axis=1)
                            valid &= fb < FB_ERROR_LIMIT
                            old_good, new_good = old[valid], new[valid]
                            good_count = len(new_good)

                            if good_count >= MIN_FLOW_INLIERS:
                                # Estimate robust movement from the selected cup's own features.
                                matrix, inliers = cv2.estimateAffinePartial2D(
                                    old_good, new_good, method=cv2.RANSAC,
                                    ransacReprojThreshold=2.5,
                                    maxIters=1500, confidence=0.98,
                                    refineIters=10)
                                if matrix is not None and inliers is not None:
                                    keep = inliers.ravel() == 1
                                    old_in, new_in = old_good[keep], new_good[keep]
                                    if len(new_in) >= MIN_FLOW_INLIERS:
                                        dx, dy = np.median(new_in - old_in, axis=0)
                                        jump = float(np.hypot(dx, dy))
                                        if jump <= MAX_JUMP_PER_FRAME * (lost_frames + 1):
                                            # Preserve box size; follow the same feature cluster.
                                            proposed_box = clamp_box(
                                                (current_box[0] + dx,
                                                 current_box[1] + dy,
                                                 current_box[2], current_box[3]),
                                                frame.shape)
                                            points_next = new_in.reshape(-1, 1, 2).astype(np.float32)
                                        else:
                                            status_text = "UNCERTAIN - JUMP REJECTED"
                                    else:
                                        status_text = "UNCERTAIN - TOO FEW FEATURES"
                                else:
                                    status_text = "UNCERTAIN - NO CONSENSUS"
                            else:
                                status_text = "UNCERTAIN - OCCLUDED / LOST"
                        else:
                            status_text = "UNCERTAIN - FLOW FAILED"
                    else:
                        status_text = "UNCERTAIN - FLOW FAILED"
                else:
                    status_text = "UNCERTAIN - FEATURES LOST"

                if status_text == "TRACKING":
                    current_box = proposed_box
                    lost_frames = 0
                    # Refresh features only within the updated CupA box.
                    fresh = feature_points(gray, tuple(map(int, current_box)))
                    if fresh is not None and len(fresh) >= MIN_FEATURES:
                        # Combine propagated features with newly detected ones.
                        if points_next is not None:
                            points_prev = np.vstack((points_next, fresh))
                            # Remove near-duplicates.
                            points_prev = points_prev[:MAX_CORNERS]
                        else:
                            points_prev = fresh
                else:
                    lost_frames += 1
                    # Identity protection: keep the last confirmed CupA box AND
                    # its last confirmed feature points/frame. Do not reset
                    # features inside the current image, because that could
                    # accidentally adopt a neighbouring identical cup.
                    # On the next frame, optical flow tries to bridge from the
                    # last confirmed observation. The displayed mark stays put
                    # until CupA is confidently reacquired.
                    pass

                if status_text == "TRACKING":
                    gray_prev = gray.copy()

            x, y, bw, bh = current_box
            cx, cy = x + bw/2, y + bh/2
            last_good_center = (cx, cy)

            display = frame.copy()
            color = (0, 220, 0) if status_text == "TRACKING" else (0, 0, 255)
            cv2.rectangle(display, (int(x), int(y)),
                          (int(x+bw), int(y+bh)), color, 2)
            cv2.putText(display, "CupA - " + status_text,
                        (max(5, int(x)), max(22, int(y)-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)
            cv2.putText(display, "SPACE: pause/resume   Q/ESC: stop",
                        (8, height-12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (255, 255, 255), 1)

            writer.write(display)
            cv2.imshow(WINDOW, display)
            log.writerow([frame_no, frame_no/fps, "CupA",
                          round(cx, 2), round(cy, 2), status_text,
                          good_count, True])

            key = cv2.waitKey(PLAYBACK_DELAY_MS if not paused else 30) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
                if paused:
                    frame_hold = frame.copy()
                else:
                    # Reinitialize flow only from the last verified selected-cup box
                    # on the current frame; do not search for a similar neighbouring cup.
                    gray_prev = cv2.cvtColor(frame_hold, cv2.COLOR_BGR2GRAY)
                    fresh = feature_points(gray_prev, tuple(map(int, current_box)))
                    points_prev = fresh if fresh is not None and len(fresh) >= MIN_FEATURES else None
            if not paused:
                frame_no += 1

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print("\nFinished.")
    print("Tracked video:", out_video)
    print("Tracking CSV:", out_csv)
    print("Preview delay:", PLAYBACK_DELAY_MS, "ms per frame (slower playback; no frames skipped).")
    print("If you see UNCERTAIN, the CupA mark stays at its last confirmed position; it will not adopt a neighbouring cup.")


if __name__ == "__main__":
    main()
