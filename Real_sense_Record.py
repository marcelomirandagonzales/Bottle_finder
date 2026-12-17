import os
import time
import cv2
import numpy as np
import pyrealsense2 as rs

output_dir = "realsense_frames"
os.makedirs(output_dir, exist_ok=True)

save_interval = 0.5  # Save 1 frame every 0.5 seconds
pipeline = rs.pipeline()
config = rs.config()

# Match the exact RGB resolution and FPS you use when running YOLO
config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
pipeline.start(config)

recording = False
last_saved = 0.0
count = 0

print("Press 's' to start/pause capturing, 'q' to quit.")

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue

        img = np.asanyarray(color_frame.get_data())
        now = time.time()

        if recording and (now - last_saved >= save_interval):
            filename = os.path.join(output_dir, f"rs_{count:04d}.jpg")
            cv2.imwrite(filename, img)
            count += 1
            last_saved = now

        # Draw status on a copy so text is never saved into your dataset
        preview = img.copy()
        status = f"REC ({count} saved)" if recording else f"PAUSED ({count} saved)"
        color = (0, 0, 255) if recording else (255, 255, 255)
        cv2.putText(preview, status, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.imshow("RealSense Capture", preview)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            recording = not recording
        elif key == ord("q"):
            break
finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    print(f"Done. Saved {count} frames to '{output_dir}/'.")
