import math
import os
import sys
import time

from maix import image, display, app, time, camera, uart
import cv2
import numpy as np
import math


# --- 全局常量和初始化 ---
serial = uart.UART("/dev/ttyS0", 115200)
# Maix 显示器和摄像头初始化
cam_width = 640
cam_height = 480
cam = camera.Camera(cam_width, cam_height, image.Format.FMT_BGR888)
disp = display.Display()


# 已知 A4 纸的短边实际宽度，单位厘米 (用于距离计算)
KNOWN_WIDTH = 21  # cm

# 摄像头焦距，单位像素 (此值必须为 640x480 分辨率重新校准)
# !!! 重要提示：此 FOCAL_LENGTH 值必须重新校准 !!!
# 校准方法：FOCAL_LENGTH = (已知物体像素宽度 * 物体实际距离) / 物体实际宽度
# 例如，在 60cm 处放置 21cm 宽的 A4 纸，测得其像素宽度为 X，则 FOCAL_LENGTH = (X * 60) / 21
FOCAL_LENGTH = 1216 # <--- !!! 请根据 640x480 分辨率进行实际校准和更新此值 !!!
                     # 估算值：假设焦距与分辨率成正比，1429.2 * (640/320) = 2858.4
                     # 实际使用中请务必校准！

# 矩形过滤参数 (用于检测A4纸)
min_area = 5005 * (cam_width * cam_height) // (640 * 480)
max_area = 120000 * (cam_width * cam_height) // (640 * 480)
min_aspect_ratio = 0.3  # 最小长宽比 (宽度/高度)
max_aspect_ratio = 3.    # 最大长宽比 (宽度/高度)
corner_threshold = 8  # 角点位置接近的阈值，用于合并矩形

# --- 黑白图形检测的关键参数 ---
THRESHOLD_DARK_OBJECT = 60      # 灰度值低于此阈值的像素被视为黑色物体的一部分 (例如，0-60)
THRESHOLD_WHITE_OBJECT = 200    # 灰度值高于此阈值的像素被视为白色物体的一部分 (例如，200-255)

# 图形面积阈值也按分辨率比例放大，并将 MAX_GRAPHIC_AREA 大幅放宽，以适应近距离大面积图形
MIN_GRAPHIC_AREA = 50 * (cam_width * cam_height) // (640 * 480)
MAX_GRAPHIC_AREA = int(0.9 * cam_width * cam_height) # 约 0.9 * 640 * 480 = 276480

# 三角形检测的近似精度参数：微调，使其对大轮廓也能保持足够细节
TRIANGLE_APPROX_EPSILON_FACTOR = 0.008

# 正方形检测的边长相等容忍度 (百分比)：调严格一些，减少误判
SQUARE_SIDE_EQUALITY_TOLERANCE = 0.08

# 新增：等边三角形边长相等容忍度 (百分比)
EQUILATERAL_TOLERANCE = 0.1 # 10% tolerance for side lengths to be considered equilateral


# --- 辅助函数 ---
def chuankoufasong1(tdate):
    """发送距离信息到串口，格式：@距离\n"""
    data_bytes = f'@{tdate:.2f}\n'.encode('utf-8')
    serial.write(data_bytes)
    print(f"串口发送: {data_bytes.decode().strip()}")

def chuankoufasong2(tdate):
    """发送图形尺寸信息到串口，格式：#尺寸\n"""
    data_bytes = f'#{tdate:.2f}\n'.encode('utf-8')
    serial.write(data_bytes)
    print(f"串口发送: {data_bytes.decode().strip()}")

def distance_to_camera(known_width, focal_length, pixel_width):
    """
    计算物体到摄像头的距离。
    公式：距离 = (已知实际宽度 * 焦距) / 物体在图像中的像素宽度
    """
    if pixel_width == 0:
        return float('inf')
    return (known_width * focal_length) / pixel_width

def find_circles_in_area(full_frame_to_draw_on, x_roi_offset, y_roi_offset, roi_width, roi_height, paper_pixel_width_for_scale):
    """
    在指定区域内检测圆形，并绘制它们及其估计的真实世界直径。
    同时，对于检测到的圆形，发送其直径。
    """
    if roi_width <= 0 or roi_height <= 0:
        return full_frame_to_draw_on

    A4_roi = full_frame_to_draw_on[y_roi_offset : y_roi_offset + roi_height,
                                   x_roi_offset : x_roi_offset + roi_width].copy()

    if A4_roi.shape[0] == 0 or A4_roi.shape[1] == 0:
        return full_frame_to_draw_on

    gray_roi = cv2.cvtColor(A4_roi, cv2.COLOR_BGR2GRAY)
    blurred_roi = cv2.GaussianBlur(gray_roi, (11, 11), 3)

    hough_min_dist = 30 * (cam_width / 640)
    hough_min_radius = 10 * (cam_width / 640)
    hough_max_radius = 80 * (cam_width / 640)

    circles = cv2.HoughCircles(blurred_roi, cv2.HOUGH_GRADIENT, dp=1.2, minDist=int(hough_min_dist),
                               param1=50, param2=60, minRadius=int(hough_min_radius), maxRadius=int(hough_max_radius))

    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")

        if paper_pixel_width_for_scale == 0:
            return full_frame_to_draw_on

        cm_per_pixel = KNOWN_WIDTH / paper_pixel_width_for_scale

        for (cx_roi, cy_roi, r) in circles:
            try:
                # 创建一个掩膜来更精确地检查圆度
                mask = np.zeros_like(gray_roi)
                cv2.circle(mask, (cx_roi, cy_roi), r, 255, -1)

                circle_contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                if circle_contours:
                    main_circle_contour = circle_contours[0]
                    area_contour = cv2.contourArea(main_circle_contour)
                    perimeter_contour = cv2.arcLength(main_circle_contour, True)

                    if perimeter_contour > 0:
                        circularity = 4 * np.pi * area_contour / (perimeter_contour**2)

                        # 检查圆度是否良好 (理想值为1.0)
                        if 0.85 < circularity < 1.15: # 稍微放宽范围以适应真实世界的不完美
                            cx_full = cx_roi + x_roi_offset
                            cy_full = cy_roi + y_roi_offset

                            diameter_cm = 2 * r * cm_per_pixel
                            chuankoufasong2(diameter_cm + 0.4) # 使用现有偏移量
                            cv2.circle(full_frame_to_draw_on, (cx_full, cy_full), r, (0, 255, 0), 2)
                            cv2.putText(full_frame_to_draw_on, f"Cir: {diameter_cm:.1f}cm", (cx_full - int(30 * (cam_width / 320)), cy_full + int(10 * (cam_width / 320))),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5 * (cam_width / 320), (0, 0, 255), 1)
            except Exception as e:
                print(f"圆形检测/绘制失败: {e}")
                pass

    return full_frame_to_draw_on

def find_black_white_graphics_in_area(full_frame_to_draw_on, x_roi_offset, y_roi_offset, roi_width, roi_height, paper_pixel_width_for_scale):
    """
    在指定区域内检测黑色和白色图形的轮廓，并用不同颜色绘制。
    现在支持识别等边三角形和正方形，并发送边长。
    当有多个正方形时，输出最小面积的正方形的边长。
    """
    if roi_width <= 0 or roi_height <= 0:
        return full_frame_to_draw_on

    graphic_roi = full_frame_to_draw_on[y_roi_offset : y_roi_offset + roi_height,
                                         x_roi_offset : x_roi_offset + roi_width].copy()

    if graphic_roi.shape[0] == 0 or graphic_roi.shape[1] == 0:
        return full_frame_to_draw_on

    gray_graphic_roi = cv2.cvtColor(graphic_roi, cv2.COLOR_BGR2GRAY)

    blurred_gray_roi = cv2.GaussianBlur(gray_graphic_roi, (3, 3), 0)

    cm_per_pixel = 0.0
    if paper_pixel_width_for_scale > 0:
        cm_per_pixel = KNOWN_WIDTH / paper_pixel_width_for_scale

    def get_centroid(c):
        M = cv2.moments(c)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
        else:
            x_b, y_b, w_b, h_b = cv2.boundingRect(c)
            cX = x_b + w_b // 2
            cY = y_b + h_b // 2
        return cX, cY

    # 用于存储本帧检测到的所有正方形，以便后续找出最小面积的
    current_frame_squares = []

    # 处理黑色和白色两种类型的物体
    for object_type in ['black', 'white']:
        if object_type == 'black':
            _, mask = cv2.threshold(blurred_gray_roi, THRESHOLD_DARK_OBJECT, 255, cv2.THRESH_BINARY_INV)
            color_contour = (255, 0, 0) # 蓝色用于黑色一般图形
            color_triangle_text = (255, 0, 255) # 品红色用于黑色等边三角形文本
            color_square_text = (0, 165, 255) # 橙色用于黑色正方形文本
        else: # 'white'
            # 修正拼写错误：THRESHED_WHITE_OBJECT -> THRESHOLD_WHITE_OBJECT
            _, mask = cv2.threshold(blurred_gray_roi, THRESHOLD_WHITE_OBJECT, 255, cv2.THRESH_BINARY)
            color_contour = (255, 0, 255) # 品红色用于白色一般图形
            color_triangle_text = (255, 255, 0) # 青色用于白色等边三角形文本
            color_square_text = (0, 255, 255) # 黄色用于白色正方形文本

        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        for c in contours:
            area = cv2.contourArea(c)
            if not (MIN_GRAPHIC_AREA < area < MAX_GRAPHIC_AREA):
                continue # 跳过面积不在阈值范围内的轮廓

            perimeter = cv2.arcLength(c, True)
            if perimeter == 0: # 避免除零错误
                continue
            # 使用近似多边形逼近轮廓，得到角点
            approx = cv2.approxPolyDP(c, TRIANGLE_APPROX_EPSILON_FACTOR * perimeter, True)

            shape_detected = False
            # 将当前轮廓的坐标转换为完整图像上的坐标
            c_full = c + [x_roi_offset, y_roi_offset]

            if len(approx) == 3: # 可能是三角形
                # 检查轮廓的凸包面积，避免将线段或不完整的形状识别为三角形
                hull = cv2.convexHull(c)
                hull_area = cv2.contourArea(hull)
                if hull_area > 0 and area / hull_area < 0.75: # 如果轮廓相对于其凸包来说太“尖”或不完整
                    continue # 跳过

                p1, p2, p3 = approx[0][0], approx[1][0], approx[2][0]

                side1_pixels = np.linalg.norm(p1 - p2)
                side2_pixels = np.linalg.norm(p2 - p3)
                side3_pixels = np.linalg.norm(p3 - p1)

                sides_pixels = [side1_pixels, side2_pixels, side3_pixels]
                sides_cm = [s * cm_per_pixel for s in sides_pixels]

                # 检查是否为等边三角形
                is_equilateral = True
                if max(sides_cm) > 1e-6: # 避免除零
                    for i in range(3):
                        for j in range(i + 1, 3):
                            if max(sides_cm[i], sides_cm[j]) == 0 or abs(sides_cm[i] - sides_cm[j]) / max(sides_cm[i], sides_cm[j]) > EQUILATERAL_TOLERANCE:
                                is_equilateral = False
                                break
                        if not is_equilateral:
                            break

                if is_equilateral:
                    avg_side_cm = sum(sides_cm) / 3.0
                    chuankoufasong2(avg_side_cm + 1.2) # 发送等边三角形边长（使用现有偏移量）

                    cv2.drawContours(full_frame_to_draw_on, [c_full], -1, (0, 255, 0), 2) # 绿色绘制等边三角形

                    cX, cY = get_centroid(c)
                    cX_full = cX + x_roi_offset
                    cY_full = cY + y_roi_offset

                    text_to_display = f"EqTri: {avg_side_cm:.1f}cm"
                    cv2.putText(full_frame_to_draw_on, text_to_display, (cX_full - int(50 * (cam_width / 320)), cY_full - int(10 * (cam_height / 240))),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4 * (cam_width / 320), color_triangle_text, 1)
                    shape_detected = True
                else: # 不是等边三角形，作为一般三角形绘制
                    cv2.drawContours(full_frame_to_draw_on, [c_full], -1, color_contour, 2)
                    shape_detected = True # 仍然检测到了一个多边形

            elif len(approx) == 4: # 可能是正方形/矩形
                rect = cv2.minAreaRect(c)
                (center_x, center_y), (width, height), angle = rect

                # 确保 width 总是短边，height 总是长边
                if width > height:
                    width, height = height, width
                    angle += 90

                is_square_sides = False
                if height > 0 and (height - width) / height < SQUARE_SIDE_EQUALITY_TOLERANCE:
                    is_square_sides = True

                is_square_angles = True
                if is_square_sides: # 只有边长接近才检查角度
                    pts = approx.reshape(-1, 2)
                    for i in range(4):
                        p_curr = pts[i]
                        p_prev = pts[(i - 1 + 4) % 4]
                        p_next = pts[(i + 1) % 4]

                        v1 = p_prev - p_curr
                        v2 = p_next - p_curr

                        mag_v1 = np.linalg.norm(v1)
                        mag_v2 = np.linalg.norm(v2)

                        if mag_v1 == 0 or mag_v2 == 0: # 退化点
                            is_square_angles = False
                            break

                        dot_product = np.dot(v1, v2)
                        cosine_angle = dot_product / (mag_v1 * mag_v2)

                        # 检查角度是否近似90度 (cos(90) = 0)
                        if abs(cosine_angle) > 0.2: # 稍微放宽角度容忍度以适应真实世界条件
                            is_square_angles = False
                            break
                else: # 如果边长不相等，则不是正方形
                    is_square_angles = False

                if is_square_sides and is_square_angles:
                    # 使用平均边长作为正方形的边长，提高稳定性
                    square_side_pixels = (width + height) / 2
                    square_side_cm = square_side_pixels * cm_per_pixel

                    cX, cY = get_centroid(c)
                    cX_full = cX + x_roi_offset
                    cY_full = cY + y_roi_offset

                    # 将正方形的详细信息存储起来，以便后续找出最小面积的
                    current_frame_squares.append({
                        'side_cm': square_side_cm,
                        'area': area,
                        'contour': c_full,
                        'text_pos_x': cX_full,
                        'text_pos_y': cY_full,
                        'color_text': color_square_text
                    })
                    shape_detected = True # 标记为找到正方形候选

                else: # 不是正方形，作为一般多边形绘制
                    cv2.drawContours(full_frame_to_draw_on, [c_full], -1, color_contour, 2)
                    shape_detected = True # 仍然检测到了一个多边形

            if not shape_detected:
                # 如果不是识别出的特定形状 (等边三角形或正方形)，则作为一般轮廓绘制
                cv2.drawContours(full_frame_to_draw_on, [c_full], -1, color_contour, 2)

    # 在处理完所有黑色和白色轮廓后，找出最小面积的正方形
    if current_frame_squares:
        smallest_square = min(current_frame_squares, key=lambda s: s['area'])

        # 突出显示最小面积的正方形
        cv2.drawContours(full_frame_to_draw_on, [smallest_square['contour']], -1, (0, 255, 255), 3) # 黄色边框

        # 在最小正方形旁边显示信息
        text_to_display = f"Smallest Sq: {smallest_square['side_cm']:.1f}cm"
        cv2.putText(full_frame_to_draw_on, text_to_display, (smallest_square['text_pos_x'] - int(60 * (cam_width / 320)), smallest_square['text_pos_y'] + int(30 * (cam_height / 240))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * (cam_width / 320), smallest_square['color_text'], 2)
        chuankoufasong2(smallest_square['side_cm'] + 0.2) # 发送最小正方形的边长（使用现有偏移量）

    return full_frame_to_draw_on


# --- 主应用程序循环 ---
print("MaixCam A4纸识别、距离测量与圆形/图形检测系统启动...")
print(f"当前分辨率: {cam_width}x{cam_height}")
print(f"!!! 请务必重新校准 FOCAL_LENGTH ({FOCAL_LENGTH:.1f} 只是一个估算值) !!!")

while not app.need_exit():
    maix_img = cam.read()

    if maix_img is None:
        print("捕获图像失败，正在重试...")
        time.sleep_ms(100) # 小延迟，避免繁忙等待
        continue

    img_cv = image.image2cv(maix_img, ensure_bgr=True, copy=False)
    display_frame = img_cv.copy()

    # --- 矩形检测逻辑 (用于识别A4纸) ---
    gray = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)
    kernel = np.ones((3, 3), np.uint8)
    dilated_edges = cv2.dilate(edged, kernel, iterations=1)
    contours, hierarchy = cv2.findContours(dilated_edges.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    rectangles = []
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
        if len(approx) == 4:
            area = cv2.contourArea(approx)
            x, y, w, h = cv2.boundingRect(approx)
            aspect_ratio = float(w) / h if h != 0 else 0

            # 过滤出符合A4纸特征的矩形
            if min_area < area < max_area and min_aspect_ratio < aspect_ratio < max_aspect_ratio:
                rectangles.append(approx)

    merged_rectangles = []
    for rect in rectangles:
        found_match = False
        for i, merged_rect in enumerate(merged_rectangles):
            # 检查当前矩形是否与已合并的矩形显著重叠或非常接近
            corner_matches = 0
            for corner1 in rect.reshape(-1, 2): # 将 approx 扁平化以获得 (x,y) 点
                for corner2 in merged_rect.reshape(-1, 2):
                    distance = np.linalg.norm(np.array(corner1) - np.array(corner2))
                    if distance < corner_threshold:
                        corner_matches += 1
                        break
            if corner_matches >= 3: # 如果有3个或更多角点接近，则认为是同一个或重叠的矩形
                found_match = True
                # 如果当前矩形的面积更大，则可能是一个更好的检测，替换掉已合并的矩形
                if cv2.contourArea(rect) > cv2.contourArea(merged_rect):
                    merged_rectangles[i] = rect
                break
        if not found_match:
            merged_rectangles.append(rect)

    # 将合并后的矩形按面积降序排序，取最大的两个 (A4纸和可能的内框)
    merged_rectangles.sort(key=lambda r: cv2.contourArea(r), reverse=True)

    # 限制只处理最大的两个矩形，以避免处理过多不相关的矩形
    if len(merged_rectangles) > 2:
        merged_rectangles = merged_rectangles[:2]

    # --- 整合距离计算和圆形/黑白图形检测 ---
    outer_frame_detected = False
    if len(merged_rectangles) >= 1:
        outer_rect = merged_rectangles[0]
        x_paper, y_paper, w_paper, h_paper = cv2.boundingRect(outer_rect)

        # 确保宽度不为零，避免在距离计算中出现除零错误
        if w_paper > 0:
            dist_cm = distance_to_camera(KNOWN_WIDTH, FOCAL_LENGTH, w_paper)
            chuankoufasong1(dist_cm) # 发送距离
            cv2.putText(display_frame, f"Dist: {dist_cm:.1f} cm", (x_paper, y_paper - int(30 * (cam_height / 240))),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7 * (cam_width / 320), (0, 0, 255), 2)
        else:
            print("检测到的纸张宽度为零，无法计算距离。")

        cv2.drawContours(display_frame, [outer_rect], -1, (0, 0, 255), 2) # 红色边框绘制外部A4纸

        outer_frame_detected = True

        if len(merged_rectangles) == 2:
            inner_rect = merged_rectangles[1]
            x_inner, y_inner, w_inner, h_inner = cv2.boundingRect(inner_rect)
            # 简单检查内矩形是否实际在外部矩形内部且明显更小
            is_inside = (x_inner >= x_paper and y_inner >= y_paper and
                         x_inner + w_inner <= x_paper + w_paper and
                         y_inner + h_inner <= y_paper + h_paper)

            if is_inside and cv2.contourArea(inner_rect) < cv2.contourArea(outer_rect) * 0.9: # 内矩形应小于外矩形
                cv2.drawContours(display_frame, [inner_rect], -1, (0, 255, 0), 2) # 绿色边框绘制内部矩形
                cv2.putText(display_frame,"Inner Rect",  (x_inner, y_inner - int(10 * (cam_height / 240))),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5 * (cam_width / 320), (0, 255, 0), 2)

        # 在检测到的 A4 纸 (外框) 区域内检测并绘制圆形，同时发送直径
        find_circles_in_area(display_frame, x_paper, y_paper, w_paper, h_paper, w_paper)

        # 在检测到的 A4 纸区域内检测并绘制黑白图形 (等边三角形，正方形)，并发送边长
        find_black_white_graphics_in_area(display_frame, x_paper, y_paper, w_paper, h_paper, w_paper)

    if not outer_frame_detected:
        cv2.putText(display_frame, "A4 Paper Not Found", (20, display_frame.shape[0] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7 * (cam_width / 320), (0, 0, 255), 2)

    img_to_show = image.cv2image(display_frame, bgr=True, copy=False)

    disp.show(img_to_show)

print("MaixCam 系统已退出。")
