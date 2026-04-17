import pyrealsense2 as rs
import numpy as np
import cv2
from fastsam import FastSAM

# 初始化 FastSAM 模型
model = FastSAM("weights/FastSAM-s.pt")
device = "cpu"  # 根据你的环境改成"cuda"加速

# 初始化 RealSense
pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

profile = pipeline.start(config)
depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()

click_point = None  # 记录鼠标点击点
mask = None         # 记录最新分割结果

# 鼠标回调函数，检测左键点击，更新点击点
def mouse_callback(event, x, y, flags, param):
    global click_point
    if event == cv2.EVENT_LBUTTONDOWN:
        click_point = (x, y)
        print(f"Clicked point: {click_point}")

cv2.namedWindow("Camera + Segmentation")
cv2.setMouseCallback("Camera + Segmentation", mouse_callback)

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        if not color_frame or not depth_frame:
            continue

        color_img = np.asanyarray(color_frame.get_data())
        depth_img = np.asanyarray(depth_frame.get_data())

        vis = color_img.copy()

        if click_point is not None:
            # FastSAM 单点分割，仅传入点击点坐标
            # coords 需要是 [[x, y]]
            coords = np.array([click_point])
            # 点标签: 1 表示前景点
            labels = np.array([1])

            results = model.predict(
                vis,
                points=coords,
                point_labels=labels,
                multimask_output=False,  # 单mask输出
                device=device
            )

            mask = results.masks[0].cpu().numpy()

            # 将 mask 区域用半透明红色叠加显示
            vis[mask == 1] = vis[mask == 1] * 0.4 + np.array([0, 0, 255]) * 0.6

        cv2.imshow("Camera + Segmentation", vis)

        key = cv2.waitKey(1)
        if key & 0xFF == ord('q'):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()