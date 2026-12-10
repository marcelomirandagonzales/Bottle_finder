import pyrealsense2 as rs
import numpy as np
import cv2

pipeline = rs.pipeline()
print("Starting camera...")
config = rs.config()
config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
pipeline.start(config)

try:
    while True:
        frames = pipeline.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        if not depth_frame:
            continue

        # width, height = depth_frame.get_width(), depth_frame.get_height()
        # dist = depth_frame.get_distance(width // 2, height // 2)
        # print(f"The camera is facing an object {dist:.5f} meters away", end="\r")

        depth_image = np.asanyarray(depth_frame.get_data())

        depth_8bit = cv2.convertScaleAbs(depth_image, alpha=0.03)
        depth_colormap = cv2.applyColorMap(depth_8bit, cv2.COLORMAP_JET)

        cv2.imshow('RealSense', depth_colormap)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pipeline.stop() # Stop streaming

