from fastsam import FastSAM, FastSAMPrompt
import pyrealsense2 as rs
import numpy as np
import cv2

# ------------------------
# 1. FastSAM 模型
# ------------------------
model_path = "weights/FastSAM-s.pt"
device = "cpu"

print("Loading model...")
model = FastSAM(model_path)
print("FastSAM model loaded.")

# ------------------------
# 2. RealSense 初始化
# ------------------------
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

print("Starting RealSense...")
pipeline.start(config)
print("RealSense started.")

# ------------------------
# 3. 交互全局变量
# ------------------------
current_masks = None        # 当前帧所有 mask（list of tensors）
selected_mask_index = -1    # 当前选中 mask 的索引，-1 表示未选中

win_all = "FastSAM - All masks (green) + selected (red)"
win_only = "FastSAM - Only selected contour (red)"

def mouse_callback(event, x, y, flags, param):
    """
    鼠标点击回调：在当前帧的已有 masks 里，找到包含 (x, y) 的那个 mask
    """
    global selected_mask_index, current_masks

    if event == cv2.EVENT_LBUTTONDOWN:
        if current_masks is None or len(current_masks) == 0:
            print("No masks available yet.")
            return

        img = param  # 当前帧原图
        h, w = img.shape[:2]

        if not (0 <= x < w and 0 <= y < h):
            print(f"Click ({x}, {y}) out of image bounds.")
            return

        found = False
        for i, m in enumerate(current_masks):
            m_np = m.cpu().numpy()
            if m_np.shape[0] != h or m_np.shape[1] != w:
                continue
            if m_np[y, x] == 1:
                selected_mask_index = i
                found = True
                print(f"Selected mask index: {i} at point ({x}, {y})")
                break

        if not found:
            selected_mask_index = -1
            print(f"Clicked at ({x}, {y}), no mask found, selection cleared.")


cv2.namedWindow(win_all)
cv2.namedWindow(win_only)

# ------------------------
# 4. 实时循环
# ------------------------
try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue

        img = np.asanyarray(color_frame.get_data())

        # 为鼠标回调绑定当前图像
        cv2.setMouseCallback(win_all, mouse_callback, param=img)

        # FastSAM 推理
        results = model(img, device=device, retina_masks=True)
        prompt = FastSAMPrompt(img, results, device=device)
        masks = prompt.everything_prompt()

        # 更新当前帧 masks
        current_masks = masks

        # ---------- 窗口一：所有 mask 绿色 + 选中红圈 ----------
        result_img = img.copy()
        overlay = result_img.copy()
        for m in masks:
            m_np = m.cpu().numpy().astype(bool)
            overlay[m_np] = (0, 255, 0)  # 绿色

        alpha = 0.4
        result_img = cv2.addWeighted(overlay, alpha, result_img, 1 - alpha, 0)

        if 0 <= selected_mask_index < len(masks):
            sel = masks[selected_mask_index].cpu().numpy().astype(np.uint8) * 255
            contours, _ = cv2.findContours(sel, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(result_img, contours, -1, (0, 0, 255), 2)  # 红色边缘

        cv2.imshow(win_all, result_img)

        # ---------- 窗口二：原图 + 只有选中 mask 的红圈 ----------
        only_red_img = img.copy()
        if 0 <= selected_mask_index < len(masks):
            m = masks[selected_mask_index].cpu().numpy().astype(np.uint8)
            np.save("/home/zddd/tmp/mask.npy", m)
            np.save("/home/zddd/tmp/rgb.npy", img)
            print("Saved mask and rgb for FoundationPose.")

        cv2.imshow(win_only, only_red_img)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()