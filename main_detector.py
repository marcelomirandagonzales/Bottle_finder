import bottledetector_live as bd
import Camera_frames

import pyrealsense2 as rs

from ultralytics import YOLO
from ultralytics.engine.results import Results
from norfair import Detection
from typing import List
import matplotlib.pyplot as plt
import numpy as np
import cv2


def main():

    # Starting bottle detector model and configuring camera for recognition
    model = bd.BottleDetector()

    pipeline = rs.pipeline()

    config = rs.config()

    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)

    profile = pipeline.start(config)

    try:
        while True:
            # Getting color frame from camera and displaying it
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()

            color_image = np.asanyarray(color_frame.get_data())
            cv2.imshow('RealSense', color_image)

            # Allowing user to quit the program by pressing 'q' and checking if a color frame is available
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            if not color_frame:
                continue


            # Getting detections from the model
            nf_detections, pos = model.predict_frame(color_image, 0.5)
            print(pos)
            print(len(nf_detections))


            # If a bottle is detected, the camera will switch to depth mode and get the distance to the object
            if len(nf_detections) > 0:
                print("Bottle detected!")

                # Save image with bounding box to file
                cv2.rectangle(color_image, [int(pos[0][0]), int(pos[0][1])], [int(pos[1][0]), int(pos[1][1])], (0, 0, 0), 3)
                cv2.imwrite("Images/detected_bottle.jpg", color_image)

                try:

                    print("Stopping camera...")
                    pipeline.stop()

                    # Switch to depth mode
                    pipeline = rs.pipeline()
                    config = rs.config()
                    config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
                    pipeline.start(config)

                    # Getting the depth frame 
                    frames = pipeline.wait_for_frames()
                    depth_frame = frames.get_depth_frame()

                    #print size of depth frame
                    print("Depth frame size:", depth_frame.get_width(), "x", depth_frame.get_height())

                    if not depth_frame:
                        print("No depth frame available")
                        continue

                    # Save depth image to file with rectangle around detected bottle
                    depth_image = np.asanyarray(depth_frame.get_data())
                    depth_8bit = cv2.convertScaleAbs(depth_image, alpha=0.03)
                    depth_colormap = cv2.applyColorMap(depth_8bit, cv2.COLORMAP_JET)
                    cv2.rectangle(depth_colormap, [int(pos[0][0]), int(pos[0][1])], [int(pos[1][0]), int(pos[1][1])], (0, 0, 0), 3)
                    cv2.imwrite("Images/detected_bottle_depth.jpg", depth_colormap)
                    
                    distances = []

                    x1, y1 = pos[0]
                    x2, y2 = pos[1]


                    for i in range(int(x1), int(x2)):
                        for j in range(int(y1), int(y2)):
                            dist = depth_frame.get_distance(i, j)
                            if dist > 0 and dist < 3:
                                distances.append(dist)
                        else:
                            continue


                    print("Max distance: ", max(distances))
                    print("Min distance: ", min(distances))
                    print(f"The camera is facing an object {np.mean(distances):.5f} meters away", end="\r")

                    # Plot histogram of distances and pause script until user closes the plot

                    plt.hist(distances, bins=30)
                    plt.title("Histogram of distances")
                    plt.xlabel("Distance (m)")
                    plt.ylabel("Frequency")
                    plt.show()

                    input("Press Enter to continue...")


                    pipeline.stop()

                    pipeline = rs.pipeline()

                    config = rs.config()

                    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

                    profile = pipeline.start(config)

                except Exception as e:
                    print(f"Error occurred while getting depth: {e}")


    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    print("Starting camera...")
    main()