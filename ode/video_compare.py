"""录制一次连续物理仿真，并与原视频、原音轨按同一时间轴合成。"""
import argparse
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
from video_imitation import HEADER, SHOE_HEADER, NAMES, Imitation, summarize, turn_angle


def record(video, reference, out, seed):
    policy=json.loads((out/"policy.json").read_text())
    if seed is None:
        reports=json.loads((out/"evaluation.json").read_text())
        passed=sorted(int(k) for k,v in reports.items() if v["completed"])
        if not passed:
            raise RuntimeError("这组策略尚未在评估中完成整段视频。")
        seed=passed[0]
    params=policy["parameters"]
    weights=np.r_[[params[n] for n in NAMES],np.asarray(policy.get("event_adjustments",[])).ravel()]
    accents=policy.get("accents")
    performance=None
    if "performance" in policy:
        from video_expression import load_performance, performance_metrics
        performance=load_performance(reference,out,policy["performance"])
        accents=np.array(accents)
        accents[:,:4]*=np.array(performance.config["accent_scale"])[:,None]
    track_feet=performance is not None and "footwork" in performance.config
    bot=Imitation(reference)
    model=bot.m
    model.vis.quality.offsamples=2
    model.vis.quality.shadowsize=1024
    renderer=mj.Renderer(model,height=704,width=724)
    cam=mj.MjvCamera()
    cam.azimuth,cam.elevation,cam.distance=164,-8,.50
    cam.lookat[:]=(0,0,.115)
    opt=mj.MjvOption()
    opt.sitegroup[:]=0
    try:
        with tempfile.TemporaryDirectory(dir=out) as directory:
            temp=Path(directory)
            head=Image.new("RGB",(1120,56),(21,30,38))
            draw=ImageDraw.Draw(head)
            bold,small,zh=caption_fonts()
            draw.text((18,9),"原舞" if zh else "Source",font=bold,fill="white")
            draw.text((416,9),"MicroDuck 仿真" if zh else "MicroDuck simulation",font=bold,fill="white")
            draw.text((981,19),"MuJoCo / BAM",font=small,fill=(183,202,212))
            head.save(temp/"header.png")
            with imageio.get_writer(str(temp/"duck.mp4"), fps=25,codec="libx264",
                                    macro_block_size=1,quality=9,ffmpeg_log_level="error") as writer:
                def frame(robot,tick):
                    if tick%2:
                        return
                    cam.lookat[:2]+=.18*(robot.d.qpos[:2]-cam.lookat[:2])
                    renderer.update_scene(robot.d,camera=cam,scene_option=opt)
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION]=0
                    writer.append_data(renderer.render())
                rows,ok=bot.simulate(weights,seed,frame,pivot=policy.get("pivot"),accents=accents,
                                     performance=performance,measure_feet=track_feet)
            if not ok or len(rows)!=len(bot.time):
                raise RuntimeError(f"连续录制在 {len(rows)*.02:.2f} 秒终止")
            # 原图保持比例。末尾多补两帧供 60→25 fps 对齐，最终以机器人画面长度截断。
            layout=("[0:v]setpts=PTS-STARTPTS,fps=25,scale=396:704:force_original_aspect_ratio=decrease,"
                    "pad=396:704:(ow-iw)/2:(oh-ih)/2,setsar=1,tpad=stop_mode=clone:stop_duration=0.08[l];"
                    "[l][1:v]hstack=inputs=2:shortest=1[body];[2:v][body]vstack=inputs=2:shortest=1[v]")
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error","-i",str(video),
                            "-i",str(temp/"duck.mp4"),"-loop","1","-framerate","25","-i",str(temp/"header.png"),
                            "-filter_complex",layout,"-map","[v]","-map","0:a:0?","-c:v","libx264","-crf","18",
                            "-pix_fmt","yuv420p","-c:a","aac","-b:a","192k","-movflags","+faststart",
                            str(temp/"comparison.mp4")],check=True)
            np.savetxt(out/"recorded-motion.csv",rows,delimiter=",",header=HEADER+(SHOE_HEADER if track_feet else ""),
                       comments="",fmt="%.6f")
            report=dict(seed=seed,**summarize(bot,rows,ok))
            if bot.turn:
                report["turn_degrees"]=round(float(np.degrees(turn_angle(bot,rows))),1)
            if performance is not None:
                report.update(performance_metrics(bot,rows))
            if track_feet:
                from video_footwork import shoe_metrics
                report.update(shoe_metrics(performance.shoes,rows))
            (out/"recording.json").write_text(json.dumps(report,indent=2))
            (temp/"comparison.mp4").replace(out/"comparison.mp4")
    finally:
        renderer.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("video","reference","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--seed",type=int,help="默认录制评估中序号最小且完整跳完的种子")
    args=parser.parse_args()
    record(args.video,args.reference,args.output,args.seed)
