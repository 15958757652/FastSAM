import pyrealsense2 as rs
import numpy as np
import cv2
import torch
from fastsam import FastSAM

def main():
    # 1. 初始化RealSense相机管线
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)  # 配置彩色流
    
    pipeline.start(config)
    
    # 2. 加载FastSAM模型（根据你模型路径调整）
    model_path = "FastSAM.pt"
    model = FastSAM(model_path)
    
    # 3. 初始化变量实现简单跟踪逻辑（这里跟踪第一帧检测到的第一个目标）
    tracked_mask = None
    
    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            
            # 转换为numpy数组
            color_image = np.asanyarray(color_frame.get_data())
            
            # FastSAM分割预测
            masks, boxes, scores, class_ids = model.predict(color_image, device="cuda" if torch.cuda.is_available() else "cpu")
            
            # 简单示范：跟踪第一个成功检测的物体
            if len(masks) > 0:
                tracked_mask = masks[0]  # 记录当前目标掩码
            
            # 画出掩码和边界框
            output_image = color_image.copy()
            if tracked_mask is not None:
                # 显示掩码（半透明红色）
                mask_color = np.zeros_like(output_image)
                mask_color[tracked_mask] = [0,0,255]
                output_image = cv2.addWeighted(output_image, 1.0, mask_color, 0.5, 0)
                
                # 边界框
                box = boxes[0]
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(output_image, (x1,y1), (x2,y2), (0,255,0), 2)
                
            # 显示帧率和提示信息
            cv2.putText(output_image, "Press q to quit", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
            
            # 显示结果
            cv2.imshow('FastSAM RealSense Segmentation & Tracking', output_image)
            
            # 按q退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()