import os
import time
import numpy as np
import cv2
import torch
from fastsam import FastSAM  # 请确认FastSAM正确安装并导入

def main():
    shared_dir = "/mnt/d/realsense_shared"
    image_path = os.path.join(shared_dir, "color_latest.jpg")
    
    if not os.path.exists(image_path):
        print(f"等待图像文件生成：{image_path}")
    
    model_path = "FastSAM.pt"  # FastSAM权重文件路径
    model = FastSAM(model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"FastSAM加载完成，运行设备：{device}")
    
    tracked_id = None
    previous_box = None
    
    while True:
        if not os.path.exists(image_path):
            time.sleep(0.1)
            continue
        
        image = cv2.imread(image_path)
        if image is None:
            print("图像读取失败，稍后重试")
            time.sleep(0.1)
            continue
        
        masks, boxes, scores, class_ids = model.predict(image, device=device)
        
        if len(masks) == 0:
            tracked_id = None
            previous_box = None
        else:
            if tracked_id is None:
                best_idx = np.argmax(scores)
                tracked_id = best_idx
                previous_box = boxes[best_idx]
            else:
                def box_center(box):
                    x1, y1, x2, y2 = box
                    return ((x1 + x2) / 2, (y1 + y2) / 2)

                prev_cx, prev_cy = box_center(previous_box)
                distances = []
                for b in boxes:
                    cx, cy = box_center(b)
                    distances.append((cx - prev_cx) ** 2 + (cy - prev_cy) ** 2)
                
                tracked_id = np.argmin(distances)
                previous_box = boxes[tracked_id]
        
        vis = image.copy()
        for i, mask in enumerate(masks):
            mask_color = (0, 0, 255) if i == tracked_id else (0, 255, 0)
            colored_mask = np.zeros_like(vis)
            colored_mask[mask] = mask_color
            vis = cv2.addWeighted(vis, 1.0, colored_mask, 0.5, 0)

            x1, y1, x2, y2 = map(int, boxes[i])
            cv2.rectangle(vis, (x1, y1), (x2, y2), mask_color, 2)
            label = f"ID:{i} Score:{scores[i]:.2f}"
            if i == tracked_id:
                label += " [Tracked]"
            cv2.putText(vis, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, mask_color, 2)
        
        cv2.imshow("FastSAM Realsense Tracking", vis)
        
        if cv2.waitKey(1) & 0xFF == 27:  # 按 ESC 退出
            print("退出程序")
            break
        
        # 小延时避免CPU过高
        time.sleep(0.01)
    
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()