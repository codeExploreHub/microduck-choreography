"""Record one uninterrupted physics rollout and mux the matching original arrangement."""
import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from beat_dance import BPM, DT, DURATION
import beat_dance
from music import BEAT, THEME, write_song

FPS = 25
WIDTH, HEIGHT = 1024, 576


def font(name, size):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/" + name + ".ttf", size)


def caption_fonts():
    for regular, bold in (
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
        ("/mnt/c/Windows/Fonts/msyh.ttc", "/mnt/c/Windows/Fonts/msyhbd.ttc"),
    ):
        if Path(regular).is_file() and Path(bold).is_file():
            return ImageFont.truetype(bold,26), ImageFont.truetype(regular,17), True
    return font("DejaVuSans-Bold",23), font("DejaVuSans",17), False


class Stage:
    def __init__(self, duck, marching=False, suite=False):
        model = duck.m
        self.marching = marching
        self.suite = suite
        tile = model.texture("groundplane").id
        start = model.tex_adr[tile]
        width, height, channels = (int(a[tile]) for a in
                                   (model.tex_width, model.tex_height, model.tex_nchannel))
        surface = model.tex_data[start:start + width*height*channels].reshape(height,width,channels)
        surface[:,:,:3] = (44,57,67)
        surface[:height//2,:width//2,:3] = (48,62,70)
        surface[height//2:,width//2:,:3] = (48,62,70)
        model.vis.headlight.ambient[:] = (.43,.43,.45)
        if marching or suite:
            model.vis.quality.offsamples = 2
            model.vis.quality.shadowsize = 1024
        self.renderer = mj.Renderer(model, height=HEIGHT, width=WIDTH)
        self.cam = mj.MjvCamera()
        self.cam.lookat[:] = (0,0,.132)
        self.cam.distance, self.cam.azimuth, self.cam.elevation = .46, 146, -12
        if marching or suite:
            self.cam.distance, self.cam.azimuth, self.cam.elevation = .51, 153, -8
            self.cam.lookat[2] = .123
        self.option = mj.MjvOption()
        self.option.sitegroup[:] = 0
        self.title = font("DejaVuSans-Bold", 23)
        self.small = font("DejaVuSans", 15)
        self.counter = font("DejaVuSansMono", 16)
        if suite:
            self.cam.azimuth = 147
            self.zh_title,self.zh,self.chinese_captions=caption_fonts()

    def frame(self, duck, tick):
        if self.marching or self.suite:
            self.cam.lookat[:2] += .13*(duck.d.qpos[:2]-self.cam.lookat[:2])
        if self.marching:
            mat = duck.d.xmat[duck.trunk]
            heading = np.degrees(np.arctan2(mat[3],mat[0])) + 153
            self.cam.azimuth += .06*((heading-self.cam.azimuth+180)%360-180)
        self.renderer.update_scene(duck.d, camera=self.cam, scene_option=self.option)
        self.renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        raw = self.renderer.render()
        image = Image.fromarray(raw)
        draw = ImageDraw.Draw(image, "RGBA")
        if self.suite:
            draw.rounded_rectangle((28,26,243,108),radius=12,fill=(11,22,35,202))
            draw.text((44,33),"欢乐颂" if self.chinese_captions else "ODE TO JOY",font=self.zh_title,fill=(247,245,240,255))
            seconds=tick*DT
            labels=(("摇首迎拍","扭身回望","双弹与定格","摆腿收束","鞠躬谢幕") if self.chinese_captions else
                    ("Greeting","Swivel","Dip and hold","Leg swings","Closing bow"))
            label=labels[sum(seconds>=boundary for boundary in (8,16,24,30))]
            draw.text((44,76),label,font=self.zh,fill=(246,210,145,255))
        else:
            draw.rounded_rectangle((28,26,235,99), radius=12, fill=(11,22,35,202))
            draw.text((44,35), "ODE TO JOY", font=self.title, fill=(247,245,240,255))
            draw.text((44,69), "MicroDuck   /   120 BPM", font=self.small, fill=(197,221,221,255))
        if self.marching:
            draw.rounded_rectangle((28,438,241,547),radius=12,fill=(11,22,35,210))
            draw.text((43,448),"SOLE CLEARANCE",font=self.small,fill=(199,218,220,255))
            for side,label in enumerate(("L","R")):
                h=max(0.,1000*duck.sole_height(side))
                y=480+side*30
                draw.text((44,y-5),label,font=self.counter,fill=(246,244,238,255))
                draw.rounded_rectangle((68,y,153,y+8),radius=4,fill=(73,96,106,255))
                if h>1:
                    draw.rounded_rectangle((68,y,68+min(85,h*2),y+8),radius=4,fill=(255,203,111,255))
                draw.text((163,y-5),f"{h:2.0f} mm",font=self.counter,fill=(246,244,238,255))
        beat = min(63, tick//round(BEAT/DT))
        draw.rounded_rectangle((788,494,994,547), radius=12, fill=(11,22,35,210))
        draw.text((802,510), f"BAR {beat//4+1:02}/16", font=self.counter, fill=(244,245,240,255))
        for j in range(4):
            x = 911+20*j
            color = (255,203,111,255) if j == beat%4 else (112,139,148,255)
            draw.ellipse((x,516,x+9,525), fill=color)
        return np.asarray(image)

    def close(self):
        self.renderer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    versions=parser.add_mutually_exclusive_group()
    versions.add_argument("--march", action="store_true", help="record the alternating footstep policy")
    versions.add_argument("--suite", action="store_true", help="record the four-phrase choreography")
    parser.add_argument("--seed", type=int, default=901)
    args = parser.parse_args()
    assert DURATION == len(THEME)*4*BEAT and BPM*BEAT == 60 and FPS*DT*2 == 1
    if args.suite:
        import suite as routine
        duck=routine.Suite()
        video_name="Ode-to-Joy-Suite.mp4"
        header=routine.HEADER
    elif args.march:
        import march as routine
        duck = routine.March()
        video_name = "Ode-to-Joy-March.mp4"
        header = routine.HEADER
    else:
        routine = beat_dance
        duck = routine.Duck()
        video_name = "Ode-to-Joy.mp4"
        header = "seconds,base_height_m,trunk_pitch_rad,trunk_roll_rad,head_pitch_relative_rad,head_yaw_rad,base_x_m,base_y_m"
    policy = routine.weights()
    stage = Stage(duck,marching=args.march,suite=args.suite)
    out = routine.OUT
    out.mkdir(exist_ok=True,parents=True)
    try:
        if args.preview:
            def still(robot,tick):
                if tick == 30:
                    Image.fromarray(stage.frame(robot,tick)).save(out/"preview.jpg",quality=90)
            duck.rollout(policy,args.seed,0,1,still)
            return

        with tempfile.TemporaryDirectory(dir=out) as temp:
            folder = Path(temp)
            silent, song, muxed = (folder/n for n in ("silent.mp4","song.wav","performance.mp4"))
            write_song(song)
            frames = 0
            with imageio.get_writer(str(silent), fps=FPS, codec="libx264", quality=8,
                                    pixelformat="yuv420p", ffmpeg_log_level="error") as writer:
                def record(robot,tick):
                    nonlocal frames
                    frame = stage.frame(robot,tick)
                    writer.append_data(frame)
                    frames += 1
                    if tick == 30:
                        Image.fromarray(frame).save(folder/"poster.jpg",quality=92)
                    if frames % 100 == 0:
                        print(f"Rendered {frames}/{int(FPS*DURATION)} frames",flush=True)
                _, data, complete = duck.rollout(policy,args.seed,0,DURATION,record)
            if not complete or len(data) != round(DURATION/DT) or frames != round(FPS*DURATION):
                raise RuntimeError("The uninterrupted rollout did not reach the final beat.")
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error",
                            "-i",str(silent),"-i",str(song),"-map","0:v:0","-map","1:a:0",
                            "-c:v","copy","-c:a","aac","-b:a","192k","-movflags","+faststart",str(muxed)],check=True)
            result = dict(seed=args.seed, control_hz=round(1/DT), frames=frames, fps=FPS,
                          **routine.metrics(data,complete))
            if args.march:
                result["timing_seconds"] = policy[len(routine.LABELS):].tolist()
            np.savetxt(out/"recorded-motion.csv",data,fmt="%.7f",delimiter=",",comments="",header=header)
            (out/"recording.json").write_text(json.dumps(result,indent=2))
            (folder/"poster.jpg").replace(out/"poster.jpg")
            muxed.replace(out/video_name)
            print(json.dumps({k:v for k,v in result.items() if k!="events"}),flush=True)
    finally:
        stage.close()


if __name__ == "__main__":
    main()
