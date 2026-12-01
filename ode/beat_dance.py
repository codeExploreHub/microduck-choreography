"""Train a feedback policy on MicroDuck/BAM using episodic cross-entropy search."""
import argparse
import csv
import json
import math
import multiprocessing as mp
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from paths import RUNS, SCENE, input_file, simulation_adapter

OUT = RUNS / "ode-to-joy"
BPM = 120
PERIOD = 60 / BPM
DT = 0.02
DURATION = 64 * PERIOD
# 13 个可训练参数按 LABELS 排列。前 7 项控制点头、左右扫视、屈膝和重心侧移的幅度或相位。
# 后 6 项微调髋、踝、颈和头，并根据实测躯干俯仰角与角速度修正脚踝。
LABELS = "nod_gain nod_lead yaw_gain yaw_lead squat_gain squat_lead sway_gain hip_trim ankle_trim pitch_gain rate_gain neck_gain head_trim".split()
INITIAL = np.array([.43, .30, .46, .26, .64, .3, .23, .0, .0, .3, .03, -.11, .0])
SPREAD = np.array([.16,.42,.18,.38,.24,.45,.12,.07,.09,.24,.045,.10,.09])
LOW = np.array([.12,-.5,.10,-.5,.18,-.6,.02,-.24,-.24,-.8,-.15,-.4,-.24])
HIGH = np.array([.90,1.7,1.15,1.7,1.35,1.8,.60,.24,.24,1.3,.24,.22,.24])


def musical_grid(t):
    beat = t / PERIOD
    # 一拍 0.5 秒，四句各 16 拍。强弱在句界前后各一拍内渐变，避免换句时关节猛动。
    mix = lambda boundary: np.clip((beat - boundary + 1) / 2, 0, 1)
    intensity = .75 + .12*mix(16) - .19*mix(32) + .32*mix(48)
    # Finish with the final half note sustained after the last downbeat accent.
    envelope = intensity * np.clip((beat+1.0), 0, 1) * np.clip((64-beat)/.85, 0, 1)
    return envelope, 2*np.pi*beat


class Duck:
    def __init__(self):
        simulator = simulation_adapter()
        motor = simulator.load_bam_model(200, 7.4, None)
        self.m, self.d, self.bam, self.names = simulator.load_mujoco_with_bam(str(SCENE), motor, .005, .10, 6.)
        self.home = self.m.key("STAND").qpos[7:].copy()
        assert self.names[6] == "head_pitch" and self.names[11] == "right_hip_pitch"
        self.trunk = self.m.body("trunk_base").id
        self.squat = self.squat_pose()
        self.m.vis.global_.offwidth = 1024
        self.m.vis.global_.offheight = 768

    def squat_pose(self):
        # 固定基座，分别求两条腿的髋、膝、踝角。目标是把脚相对基座抬高 19 mm 并保持脚的朝向。
        # 双脚着地时，这个相对位移对应一次屈膝下蹲。返回的是相对站姿的关节角增量，供节拍信号缩放。
        m, d = self.m, self.d
        mj.mj_resetDataKeyframe(m,d,m.key("STAND").id)
        mj.mj_forward(m,d)
        pose = self.home.copy()
        for side, start in (("left",2),("right",11)):
            idx = np.arange(start,start+3)
            site = m.site(side+"_foot").id
            xyz = d.site_xpos[site].copy() + [0,0,.019]
            rot = d.site_xmat[site].reshape(3,3).copy()
            def error(q):
                d.qpos[7+idx] = q
                mj.mj_forward(m,d)
                return np.r_[(d.site_xpos[site]-xyz)*40, (d.site_xmat[site].reshape(3,3)-rot).ravel()]
            pose[idx] = least_squares(error,self.home[idx],bounds=(-1.50,1.50)).x
        return pose-self.home

    def reset(self, seed):
        # 每回合从站姿重置。关节角和基座水平速度加入小扰动（标准差分别为 0.008 rad 和 0.008 m/s），
        # 电机供电在 7.1–7.7 V 之间均匀采样。同一随机种子的候选面对相同初始条件。
        mj.mj_resetDataKeyframe(self.m,self.d,self.m.key("STAND").id)
        rng = np.random.default_rng(seed)
        self.d.qpos[7:] += rng.normal(0,.008,14)
        self.d.qvel[:2] = rng.normal(0,.008,2)
        self.bam.model.actuator.vin = rng.uniform(7.1,7.7)
        self.bam.reset(self.d.qpos)
        mj.mj_forward(self.m,self.d)

    def step(self, cmd):
        # 50 Hz 下发一次目标角，每次推进 4 个 5 ms 物理子步，每个子步都先更新 BAM 电机模型。
        self.bam.q_target[:] = cmd
        for _ in range(4):
            self.bam.update()
            mj.mj_step(self.m,self.d)

    def rollout(self, p, seed, start, seconds, capture=None):
        self.reset(seed)
        d = self.d
        ticks = round(seconds/DT)
        t = start + np.arange(-50,ticks)*DT
        amp, phase = musical_grid(t)
        # 先运行 50 个控制周期（1 秒），逐渐加入动作。下方只采集正片，热身期间也会检测失稳。
        amp *= np.clip((np.arange(t.size)-8)/38,0,1)
        nod = np.cos(phase+p[1])
        sweep = np.cos(phase/2+p[3])
        bend = .5+.5*np.cos(phase+p[5])
        leg = amp*p[4]*bend
        sway = amp*p[6]*np.sin(phase/2+p[3])
        target = self.home[None,:] + leg[:,None]*self.squat
        target[:,2:5] += sway[:,None]*self.squat[2:5]
        target[:,11:14] -= sway[:,None]*self.squat[11:14]
        target[:,5] += amp*p[11]*nod
        target[:,6] += amp*p[0]*nod + p[12]
        target[:,7] += amp*p[2]*sweep
        target[:,8] += .15*amp*np.sin(phase/2)
        target[:,2] += p[7]
        target[:,11] -= p[7]
        stats = []
        for k,cmd in enumerate(target):
            r = d.xmat[self.trunk].reshape(3,3)
            pitch = -math.asin(np.clip(r[2,0],-1,1))
            balance = np.clip(p[8]+p[9]*pitch+p[10]*d.qvel[4],-.36,.36)
            cmd[4] += balance
            cmd[13] -= balance
            if k >= 50:
                if capture and (k-50)%2 == 0:
                    capture(self,k-50)
                stats.append([t[k],d.qpos[2],pitch,math.atan2(r[2,1],r[2,2]),d.qpos[13]-self.home[6],d.qpos[14],d.qpos[0],d.qpos[1]])
            self.step(cmd)
            if d.xmat[self.trunk,8] < .66 or d.qpos[2] < .066 or not np.isfinite(d.qpos).all():
                break
        a = np.asarray(stats).reshape(-1,8)
        survived = k == len(target)-1 and d.xmat[self.trunk,8]>=.66 and d.qpos[2]>=.066
        if len(a)<1:
            return -160., a, False
        amp,phi = musical_grid(a[:,0])
        # 基于采样时刻重新计算参考值。点头和下蹲每拍一个周期，左右扫视两拍一个周期。
        # a 的列依次是时间、基座高度、躯干俯仰/侧倾、头部相对俯仰/转角、基座水平 x/y。
        # 奖励比较实测轨迹和理想动作。理想曲线没有候选的相位超前量，搜索可借此补偿电机滞后。
        ideal_nod = .38*amp*np.cos(phi)
        ideal_yaw = .44*amp*np.cos(phi/2)
        ideal_z = .113-.018*amp*(.5+.5*np.cos(phi))
        # 六项均方误差分别除以各自尺度的平方，再加权求和。按公式顺序，尺度和权重如下。
        # 点头 0.18 rad × 权重 1，扫视 0.22 rad × 0.6，基座高度 0.010 m × 0.75。
        # 躯干俯仰 0.11 rad × 0.32、侧倾 0.13 rad × 0.15，水平偏移 0.035 m × 0.18。
        # 例如每帧的高度都与目标相差 10 mm，高度项就给 loss 加 0.75。水平项对时间和两个轴一起取均值。
        loss = (np.mean(((a[:,4]-ideal_nod)/.18)**2) + .6*np.mean(((a[:,5]-ideal_yaw)/.22)**2)
                + .75*np.mean(((a[:,1]-ideal_z)/.010)**2) + .32*np.mean((a[:,2]/.11)**2)
                + .15*np.mean((a[:,3]/.13)**2) + .18*np.mean((a[:,6:8]/.035)**2))
        # 搜索取高分，所以返回负损失。半途失稳再扣 35 加上未完成比例乘 80，如完成一半就额外扣 75。
        # 热身时失稳、正片一帧都没采到时，上方直接返回 -160，避免用空数组计算均值。
        return -loss-(0 if survived else 35+80*(1-len(a)/ticks)), a, bool(survived)


def init_worker():
    global robot
    robot = Duck()


def evaluate_one(item):
    p, seed, start, seconds = item
    return robot.rollout(p,seed,start,seconds)[0]


def train():
    OUT.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(325)
    # Start from parameters obtained in the first, 18-generation short-phrase fit.
    mean = np.array(json.loads(Path(__file__).with_name("short-horizon-seed.json").read_text()))
    sigma = SPREAD*.52
    with mp.get_context("spawn").Pool(4, initializer=init_worker) as pool:
        history = []
        leaders = [mean.copy()]
        for gen in range(21):
            # 交叉熵搜索每代试 28 组参数，取分数最高的 6 组，按它们的均值和标准差更新采样分布。
            # 前 8 代轮流练 4 个八秒乐句，之后评整首 32 秒。切到全曲时扩大搜索范围，防止过早收敛。
            if gen == 8:
                sigma = np.maximum(sigma,.43*SPREAD)
            pop = np.clip(mean + rng.normal(size=(28,len(mean)))*sigma,LOW,HIGH)
            pop[:2] = [mean,leaders[-1]]
            starts = [0.,8.,16.,24.]
            start, length = (starts[gen%4],8.) if gen<8 else (0.,DURATION)
            scores = np.array(pool.map(evaluate_one, [(p,325+gen,start,length) for p in pop]))
            elite = pop[np.argsort(scores)[-6:]]
            mean = .2*mean+.8*elite.mean(0)
            sigma = np.maximum(.82*elite.std(0)+.18*sigma,.10*SPREAD)
            leaders.append(elite[-1].copy())
            history.append(dict(generation=gen,best=float(scores.max()),median=float(np.median(scores))))
            print(history[-1],flush=True)
        finalists = np.array([INITIAL,mean,*leaders[-5:]])
        scores = np.array(pool.map(evaluate_one,[(p,s,0.,DURATION) for p in finalists for s in (701,702)])).reshape(-1,2)
        best = finalists[scores.min(1).argmax()]
        # 每个候选在两种初始条件下跑全曲，取各自较低分，再选其中最高者保存。
    (OUT/"policy.json").write_text(json.dumps(dict(method="cross-entropy policy search",bpm=BPM,parameters=dict(zip(LABELS,best)),generations=history,full_length_validation=scores.tolist()),indent=2))


def metrics(a, survived):
    # 报告逐拍寻找时间最近的实测点头峰。先用 200 ms 筛选，再统计其中误差不超过 100 ms 的拍数。
    # 训练用连续轨迹误差，所以查看踩拍数量和查看 reward 能回答不同的问题。
    peaks = find_peaks(a[:,4],distance=17,prominence=.14)[0] if len(a) else []
    # Include a boundary beat only if its measured pitch actually turns downward.
    if len(a)>8 and a[0,4]>a[1,4] and a[0,4]-a[7,4]>.12:
        peaks=np.r_[0,np.asarray(peaks,dtype=int)]
    times = a[peaks,0] if len(peaks) else np.array([])
    beats = np.arange(64)*PERIOD
    matched = [float(min(abs(times-b))) for b in beats if len(times) and min(abs(times-b))<.20]
    return dict(completed=survived,seconds=round(len(a)*DT,3),score_beats=64,matched_nods=len(matched),
                nods_within_100ms=sum(e<=.100001 for e in matched),median_abs_error_ms=round(1000*np.median(matched),1) if matched else None,
                nod_peak_to_peak_deg=round(float(np.degrees(np.percentile(a[:,4],95)-np.percentile(a[:,4],5))),1) if len(a) else None,
                height_p95_p05_mm=round(float(np.ptp(np.percentile(a[:,1],[5,95]))*1000),1) if len(a) else None)


def weights():
    params=json.loads(input_file(OUT,"policy.json").read_text())["parameters"]
    return np.array([params[n] for n in LABELS])


if __name__ == "__main__":
    actions=argparse.ArgumentParser()
    actions.add_argument("action",choices=["train","evaluate","probe"])
    action=actions.parse_args().action
    OUT.mkdir(parents=True,exist_ok=True)
    if action=="train":
        train()
    else:
        duck=Duck()
        results={}
        for seed in ([901,902,903,904,905,906,907,908] if action=="evaluate" else [901]):
            score,a,ok=duck.rollout(weights() if action=="evaluate" else INITIAL,seed,0,DURATION)
            results[seed]=metrics(a,ok)
            print(seed,score,results[seed],flush=True)
        if action=="evaluate":
            (OUT/"evaluation.json").write_text(json.dumps(results,indent=2))
