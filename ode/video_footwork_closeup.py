"""在同一机位、种子、视频时间轴下对比两版策略的脚步，输出片段和整段逐步误差。"""
import argparse
import csv
import json
import os
import subprocess
import tempfile
from pathlib import Path

os.environ.setdefault("MUJOCO_GL","egl")
import imageio.v2 as imageio
import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from performance import caption_fonts
from video_expression import load_performance, performance_metrics
from video_footwork import ShoeTrack, events, shoe_metrics
from video_imitation import DT, NAMES, Imitation, summarize


def take(reference,folder,track,seed,start,end,film):
    policy=json.loads((folder/"policy.json").read_text())
    robot=Imitation(reference)
    controller=load_performance(reference,folder,policy["performance"])
    weights=np.r_[[policy["parameters"][n] for n in NAMES],np.ravel(policy["event_adjustments"])]
    accents=np.array(policy["accents"])
    accents[:,:4]*=np.asarray(controller.config["accent_scale"])[:,None]
    robot.m.vis.quality.offsamples=2
    robot.m.vis.quality.shadowsize=1024
    camera=mj.MjvCamera()
    camera.azimuth,camera.elevation,camera.distance=205,-30,.255
    camera.lookat[2]=.037
    options=mj.MjvOption()
    options.sitegroup[:]=0
    total=0
    with mj.Renderer(robot.m,height=340,width=384) as renderer, imageio.get_writer(str(film),
            fps=25,codec="libx264",macro_block_size=1,quality=9,ffmpeg_log_level="error") as writer:
        def frame(bot,i):
            nonlocal total
            if i%2 or not start<=i*DT<end:
                return
            # 机位随两脚的中点平移，朝向相对地板固定。转动相机可能把鞋尖的真实摆动抵消掉。
            camera.lookat[:2]=bot.d.site_xpos[bot.sites,:2].mean(axis=0)
            renderer.update_scene(bot.d,camera=camera,scene_option=options)
            renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION]=0
            writer.append_data(renderer.render())
            total+=1
        rows,ok=robot.simulate(weights,seed,frame,pivot=policy["pivot"],accents=accents,
                               performance=controller,measure_feet=True)
    if not ok or len(rows)!=len(robot.time) or not total:
        raise RuntimeError(f"{folder} 在种子 {seed} 只录制到 {len(rows)*DT:.2f} s，请检查仿真和特写区间")
    info={**summarize(robot,rows,ok),**performance_metrics(robot,rows),**shoe_metrics(track,rows)}
    return info,events(track,rows)[0],total


def compare(video,reference,old,new,start,end,seed,crop):
    # 编码器以 25 fps 输出；对齐到同一帧后再从原片截取声音和舞者画面。
    start,end=round(start*25)/25,round(end*25)/25
    x,y,w,h=crop
    if not (0<=start<end and x>=0 and y>=0 and w>0 and h>0 and x+w<=1 and y+h<=1):
        raise ValueError("时间段或原片裁剪区域超出了范围")
    track=ShoeTrack(reference)
    report={"seed":seed,"visible_angle_window_s":[3.2,12.3],"clip_start_s":start}
    event_rows=[]
    with tempfile.TemporaryDirectory(dir=new) as directory:
        temp=Path(directory)
        counts=[]
        for name,folder in (("previous",old),("trained",new)):
            info,steps,count=take(reference,folder,track,seed,start,end,temp/(name+".mp4"))
            report[name]=info
            event_rows.extend(dict(policy=name,**entry) for entry in steps)
            counts.append(count)
        if counts[0]!=counts[1]:
            raise RuntimeError("两次回放的帧数不同")
        seconds=counts[0]/25
        report["clip_duration_s"]=seconds
        head=Image.new("RGB",(1152,56),(21,30,38))
        draw=ImageDraw.Draw(head)
        bold,_,zh=caption_fonts()
        titles=("原舞 · 脚部","上一版","新版 · 脚尖扭转") if zh else ("Dancer","Previous","Trained footwork")
        for i,title in enumerate(titles):
            draw.text((16+384*i,8),title,fill="white",font=bold)
        head.save(temp/"head.png")
        layout=(f"[0:v]setpts=PTS-STARTPTS,fps=25,crop=iw*{w}:ih*{h}:iw*{x}:ih*{y},"
                "scale=384:340:force_original_aspect_ratio=decrease,pad=384:340:(ow-iw)/2:(oh-ih)/2,setsar=1[src];"
                "[src][1:v][2:v]hstack=inputs=3:shortest=1[body];[3:v][body]vstack=inputs=2:shortest=1[v]")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error","-ss",str(start),"-i",str(video),
                        "-i",str(temp/"previous.mp4"),"-i",str(temp/"trained.mp4"),"-loop","1","-framerate","25",
                        "-i",str(temp/"head.png"),"-filter_complex",layout,"-map","[v]","-map","0:a:0?","-t",str(seconds),
                        "-c:v","libx264","-crf","17","-pix_fmt","yuv420p","-c:a","aac","-b:a","192k",
                        "-movflags","+faststart",str(temp/"footwork-closeup.mp4")],check=True)
        (temp/"footwork-closeup.mp4").replace(new/"footwork-closeup.mp4")
    (new/"footwork-comparison.json").write_text(json.dumps(report,indent=2))
    with (new/"step-timing.csv").open("w",newline="") as stream:
        fields=list(dict.fromkeys(k for row in event_rows for k in row))
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(event_rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("video","reference","previous","trained"):
        p.add_argument(arg,type=Path)
    p.add_argument("--start",type=float,default=3.2)
    p.add_argument("--end",type=float,default=12.0)
    p.add_argument("--seed",type=int,default=901)
    p.add_argument("--crop",nargs=4,type=float,default=(.16,.55,.72,.36),metavar=("X","Y","W","H"),
                   help="原画面裁剪区域，各值为宽或高的比例")
    args=p.parse_args()
    compare(args.video,args.reference,args.previous,args.trained,args.start,args.end,args.seed,args.crop)
