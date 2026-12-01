"""提取单人舞蹈视频的参考轨迹。此步骤只需要视觉环境，无需 MuJoCo。"""
import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter


def knee_angle(hip, knee, ankle):
    thigh, shin = hip - knee, ankle - knee
    return np.arccos(np.clip(-np.dot(thigh, shin) /
                             max(1e-8, np.linalg.norm(thigh)*np.linalg.norm(shin)), -1, 1))


def project(result, width, height):
    if not result.pose_landmarks:
        return None
    pose = result.pose_landmarks[0]
    required = (11, 12, 23, 24, 25, 26, 27, 28)
    if min(pose[i].visibility for i in required) < .35:
        return None
    pix = np.array([[p.x*width, p.y*height] for p in pose])
    world = np.array([[p.x, p.y, p.z] for p in result.pose_world_landmarks[0]])
    hips = pix[[23, 24]].mean(0)
    shoulders = pix[[11, 12]].mean(0)
    scale = max(1., np.linalg.norm(hips-shoulders))
    feet = np.maximum(pix[[29, 30], 1], pix[[31, 32], 1])
    # 地面高度随舞者在画面中的位置而变。双脚做差可抵消共同的透视位移，但不能测出双脚同时腾空。
    gap = (feet[1]-feet[0])/scale
    left_knee, right_knee = [knee_angle(*world[[23+i, 25+i, 27+i]]) for i in (0, 1)]
    shoulder_axis = world[11]-world[12]
    facing = np.arctan2(shoulder_axis[2], shoulder_axis[0])
    arm = (pix[[15, 16], 0].mean()-shoulders[0])/scale
    lean = (shoulders[0]-hips[0])/scale
    ear_axis = pix[7]-pix[8]
    head_tilt = np.arctan2(ear_axis[1]*np.sign(ear_axis[0]), max(.15*scale, abs(ear_axis[0])))
    wrists=pix[[15,16]]
    ankles=pix[[27,28]]
    # 使用脚跟到前脚掌的方向。先投影到水平面，再转到舞者的髋部坐标系，
    # 这样人在转身时，机身朝向和脚尖相对髋部的内收、外展可以分别学习。
    lateral=world[23,[0,2]]-world[24,[0,2]]
    lateral/=max(1e-8,np.linalg.norm(lateral))
    front=np.array([lateral[1],-lateral[0]])
    toes=[]
    for heel,tip in ((29,31),(30,32)):
        axis=world[tip]-world[heel]
        flat=axis[[0,2]]
        bearing=np.arctan2(flat@lateral,flat@front)
        inclination=np.arctan2(axis[1],np.linalg.norm(flat))
        confidence=min(pose[heel].visibility,pose[tip].visibility)
        toes.extend((np.cos(bearing),np.sin(bearing),inclination,confidence))
    # 留下连续的抬手、开合、横移和步宽信号，以便机器人在两个明显抬脚峰之间也能跟动作。
    return [gap, left_knee, right_knee, (feet.max()-hips[1])/scale,
            lean, np.sin(facing), arm, head_tilt, np.cos(facing),
            (shoulders[1]-wrists[:,1].mean())/scale, abs(wrists[0,0]-wrists[1,0])/scale,
            (hips[0]-ankles[:,0].mean())/scale,abs(ankles[0,0]-ankles[1,0])/scale,*toes]


def extract(video, model, output):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"无法解码视频 {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    vision = mp.tasks.vision
    opts = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    times, rows = [], []
    index, next_time = 0, 0.
    try:
        with vision.PoseLandmarker.create_from_options(opts) as detector:
            while cap.grab():
                t = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
                if times and t <= times[-1]:
                    t = index/fps
                index += 1
                if t + .001 < next_time:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError("视频帧解码失败")
                h, w = frame.shape[:2]
                frame = cv2.resize(frame, (round(w*720/max(w,h)), round(h*720/max(w,h))),
                                   interpolation=cv2.INTER_AREA)
                rgb = mp.Image(image_format=mp.ImageFormat.SRGB,
                               data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                out = detector.detect_for_video(rgb, round(1000*t))
                row = project(out, w, h)
                rows.append([np.nan]*21 if row is None else row)
                times.append(t)
                next_time = (len(times))/min(fps, 30.)
    finally:
        cap.release()
    data = np.asarray(rows)
    times = np.array(times)
    if len(times) < 5:
        raise ValueError("视频太短，无法提取动作")
    valid = np.isfinite(data[:,:13]).all(axis=1)
    duration = max(times[-1]+1/fps, index/fps)
    support = np.r_[0., times[valid], duration]
    if valid.mean() < .75 or max(np.diff(support)) > .8:
        raise ValueError(f"全身关键点覆盖 {valid.mean():.1%}，最长缺口 {max(np.diff(support)):.2f} 秒")
    # 对短暂遮挡插值，把视频时间轴重采样到 50 Hz。平滑发生在产生足部目标之前。
    grid = np.arange(0, duration, .02)
    x = np.stack([np.interp(grid,times[valid],col[valid]) for col in data[:,:13].T],axis=1)
    x = gaussian_filter1d(median_filter(x,size=(3,1)),1.4,axis=0)
    gap, kl, kr, reach, lean, twist, arm, tilt, side = x[:,:9].T
    foot = np.clip((np.abs(gap)-.065)/.56,0,1)
    crouch = np.clip((np.percentile(reach,88)-reach)/.40,0,1)
    # 高度按机器人尺度映射。左右分开保留拍点，并让双脚同高时回到双支撑。
    # 后四项给机身换重、头部扫视、侧倾和转身提供参考。朝向用有界分量，避免一次转圈造成角度跳变。
    motion = np.column_stack((foot*(gap>0),foot*(gap<0),crouch,
                              np.clip(kl/1.5,0,1),np.clip(kr/1.5,0,1),
                              np.clip(lean*3,-1,1),np.clip(.67*twist+.60*arm,-1,1),
                              np.clip(tilt*2,-1,1),np.clip(twist,-1,1)))
    shoe_yaw=np.zeros((len(grid),2))
    shoe_pitch=np.zeros_like(shoe_yaw)
    shoe_visible=np.zeros_like(shoe_yaw,dtype=bool)
    for side,start in enumerate((13,17)):
        cols=data[:,start:start+4]
        good=valid & np.isfinite(cols).all(axis=1) & (cols[:,3]>=.45)
        if good.sum()<3:
            continue
        def resample(x):
            return gaussian_filter1d(median_filter(np.interp(grid,times[good],x[good]),size=3),1.5)
        shoe_yaw[:,side]=np.arctan2(resample(cols[:,1]),resample(cols[:,0]))
        shoe_pitch[:,side]=resample(cols[:,2])
        # 长遮挡保留插值供平滑过渡，评分时只使用附近 100 ms 内确实看得到鞋的时间。
        observed=times[good]
        index=np.searchsorted(observed,grid)
        distance=np.minimum(abs(grid-observed[np.maximum(0,index-1)]),
                            abs(grid-observed[np.minimum(len(observed)-1,index)]))
        shoe_visible[:,side]=distance<=.10
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output, time=grid, motion=motion, duration=duration,
                        valid_ratio=valid.mean(), source_time=times, valid=valid,
                        facing=np.unwrap(np.arctan2(twist,x[:,8])),gestures=x[:,9:13],
                        shoe_yaw=shoe_yaw,shoe_pitch=shoe_pitch,shoe_visible=shoe_visible)
    print(f"{duration:.3f} s, {valid.sum()}/{len(valid)} valid poses, "
          f"channels p95 {np.round(np.percentile(motion,95,axis=0),2)}")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("video","model","output"):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    extract(args.video,args.model,args.output)
