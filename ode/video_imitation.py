"""用单人视频参考训练有平衡反馈的 MicroDuck 策略，所有评分来自自由基座物理仿真。"""
import argparse
import json
import math
import multiprocessing as mp
from functools import cached_property
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.signal import find_peaks

from beat_dance import DT
from march import March


NAMES = ("lift crouch step_reach hip_trim ankle_bias pitch_gain pitch_rate forward_speed "
         "shift stance_width roll_gain twist head_turn head_tilt lead").split()
INITIAL = np.array([1.70,.38,.07,.17,.16,1.85,.14,1.2,.03,.02,.55,.15,.84,.46,.08])
LOW = np.array([.60,.23,-.25,-.16,-.25,.65,.025,-.6,-.53,-.19,-.8,.02,.35,.18,-.04])
HIGH = np.array([2.8,1.65,.44,.35,.38,4.4,.29,2.3,.53,.19,1.4,.58,1.45,.74,.22])
SPREAD = (HIGH-LOW)*.16
HEADER = "time_s,left_sole_m,right_sole_m,base_height_m,head_yaw_rad,head_roll_rad,trunk_roll_rad,heading_rad,left_knee_rad,right_knee_rad"
SHOE_HEADER = ",left_toe_yaw_rad,right_toe_yaw_rad,left_heel_pitch_rad,right_heel_pitch_rad"


class Imitation(March):
    def __init__(self, reference):
        super().__init__()
        with np.load(reference) as source:
            self.motion = source["motion"]
            self.time = source["time"]
            facing = source["facing"]
        # 只对视频中方向持续变化、1.6 秒内超过半圈的最强转身拟合换脚。窗口与方向由视频确定。
        self.turn=None
        half=round(.8/DT)
        if len(facing)>2*half:
            delta=facing[2*half:]-facing[:-2*half]
            i=int(np.argmax(abs(delta)))
            if abs(delta[i])>np.pi:
                center=self.time[i+half]
                self.turn=(max(0.,center-1.04),min(self.time[-1],center+1.04),float(np.sign(delta[i])))
        self.facing=facing
        self.friction = self.m.dof_frictionloss.copy()
        self.damping = self.m.dof_damping.copy()
        self.z0 = self.m.key("STAND").qpos[2]
        self.limits = self.m.jnt_range[1:].T
        self.sites = [self.m.site(n+"_foot").id for n in ("left","right")]
        self.peaks=[find_peaks(col,height=.38,prominence=.23,distance=10)[0] for col in self.motion[:,:2].T]
        # 人腿可单脚悬空很久。将每次清晰抬脚的峰时刻保留，按机器人尺度把摆动收在约 0.24 秒内。
        # 其余时间保留膝部、身体起伏和转身的连续轨迹。
        self.pulses=np.zeros((len(self.time),2))
        for side,peaks in enumerate(self.peaks):
            for i in peaks:
                phase=np.clip((self.time-self.time[i])/.12,-1,1)
                pulse=np.cos(.5*np.pi*phase)**2*(.55+.45*self.motion[i,side])
                self.pulses[:,side]=np.maximum(self.pulses[:,side],pulse)
        self.events=sorted((int(i),side) for side,peaks in enumerate(self.peaks) for i in peaks)

    @cached_property
    def sole_forward_local(self):
        # 左右脚 site 局部轴的定义不同。用独立的站姿数据标定两脚指向前掌的单位向量。
        neutral=mj.MjData(self.m)
        mj.mj_resetDataKeyframe(self.m,neutral,self.m.key("STAND").id)
        mj.mj_forward(self.m,neutral)
        front=neutral.xmat[self.trunk].reshape(3,3)[:,0]
        return np.stack([neutral.site_xmat[i].reshape(3,3).T@front for i in self.sites])

    def measured_shoes(self,heading):
        axes=np.einsum("ijk,ik->ij",self.d.site_xmat[self.sites].reshape(2,3,3),self.sole_forward_local)
        yaw=np.arctan2(axes[:,1],axes[:,0])-heading
        heel=np.arctan2(-axes[:,2],np.hypot(axes[:,0],axes[:,1]))
        return [*((yaw+np.pi)%(2*np.pi)-np.pi),*heel]

    def simulate(self, p, seed, capture=None, pivot=None, accents=None, performance=None, stop_after=None,
                 measure_feet=False):
        self.m.dof_frictionloss[:] = self.friction
        self.m.dof_damping[:] = self.damping
        self.bam.last_ts = 0.
        self.reset(seed)
        warm = 50
        t = np.arange(-warm,len(self.time))*DT
        # lead 允许提前发出目标，补偿电机迟滞。评分始终使用原视频时间。负时间仅用来从站姿渐入。
        ref = np.array([np.interp(t+p[14],self.time,col) for col in self.motion.T]).T
        fade = np.clip((t+.48)/.48,0,1)
        ref *= fade[:,None]
        left, right, dip, kl, kr, lean, head, tilt, turn = ref.T
        left,right=[np.interp(t+p[14],self.time,col)*fade for col in self.pulses.T]
        transfer = np.interp(t+p[14]+.10,self.time,self.pulses[:,0]-self.pulses[:,1])*fade
        shift_adjust=np.zeros(len(t))
        support=np.zeros((len(t),2))
        if len(p)>len(NAMES):
            # 对每次抬脚局部调整幅度、提前量、换重及支撑膝。所有事件仍在同一条连续轨迹上执行。
            lifts=np.zeros((len(t),2))
            for (idx,side),(gain,offset,shift,press,width,advance) in zip(self.events,p[len(NAMES):].reshape(-1,6),strict=True):
                when=t+p[14]+offset-self.time[idx]
                pulse=np.cos(.5*np.pi*np.clip(when/width,-1,1))**2
                loads=np.cos(.5*np.pi*np.clip((when+advance)/(width+.09),-1,1))**2
                lifts[:,side]=np.maximum(lifts[:,side],gain*pulse*(.55+.45*self.motion[idx,side]))
                support[:,1-side]+=press*loads
                shift_adjust+=(1-2*side)*shift*loads
            left,right=lifts.T
        targets = np.broadcast_to(self.home,(len(t),14)).copy()
        for hip, sign, lift, knee, load in [(2,1,left,kl,support[:,0]),(11,-1,right,kr,support[:,1])]:
            bend = p[1]*dip + p[0]*lift + .29*knee + load
            targets[:,hip:hip+3] += bend[:,None]*self.squat[hip:hip+3]
            targets[:,hip] += sign*(p[3]-p[2]*lift)
            targets[:,hip+2] += sign*p[2]*lift
            targets[:,hip-1] += p[8]*transfer + shift_adjust + .05*lean - sign*p[9]
            targets[:,hip-2] += p[11]*turn*(1-.55*np.minimum(1,np.maximum(left,right)))
        targets[:,5] -= .18*dip
        targets[:,6] += .42*dip+.12*(kl+kr)
        targets[:,7] += p[12]*head
        targets[:,8] += p[13]*tilt
        if accents is not None:
            # 用局部髋踝对转把摆动脚向前送，屈膝和侧摆提供第二种离地方式。
            # 提前换重的宽脉冲与摆腿的窄脉冲独立，便于在相邻重音之间重新站稳。
            for (idx,side),(reach,knee,abduct,transfer_gain,lead) in zip(self.events,accents,strict=True):
                hip,sign=(2,1) if side==0 else (11,-1)
                rel=t-self.time[idx]+lead
                swing=np.cos(.5*np.pi*np.clip(rel/.13,-1,1))**2
                ready=np.cos(.5*np.pi*np.clip((rel+.11)/.20,-1,1))**2
                targets[:,hip]-=sign*reach*swing
                targets[:,hip+1]+=sign*knee*swing
                targets[:,hip+2]+=sign*(reach-.50*knee)*swing
                targets[:,hip-1]+=sign*abduct*swing
                targets[:,1]+=sign*transfer_gain*ready
                targets[:,10]+=sign*transfer_gain*ready
        if pivot is not None and self.turn:
            # 人转身主要依靠脚下旋转。让左右腿交替承重时给两髋相反的周期转角，
            # 由接触摩擦带动机身转动，基座的位置和方向始终由 MuJoCo 自由求解。
            yaw,lift,shift,hz,phase,duty=pivot
            start,end,direction=self.turn
            w=np.clip((t-start)/.15,0,1)*np.clip((end-t)/.18,0,1)
            angle=2*np.pi*(t-start)*hz+phase
            for hip,sign in [(2,1),(11,-1)]:
                bend=w*lift*np.maximum(0.,sign*np.sin(angle))**duty
                targets[:,hip:hip+3]+=bend[:,None]*self.squat[hip:hip+3]
                targets[:,hip-2]+=direction*yaw*w*sign*np.cos(angle)
                targets[:,hip-1]+=w*shift*np.sin(angle+.65)
        if performance is not None:
            performance.prepare(self,t,targets)
        rows=[]
        d=self.d
        commands=targets if stop_after is None else targets[:warm+stop_after]
        for k,cmd in enumerate(commands):
            r=d.xmat[self.trunk]
            pitch=math.asin(max(-1.,min(1.,-r[6])))
            roll=math.atan2(r[7],r[8])
            speed=r[0]*d.qvel[0]+r[3]*d.qvel[1]
            center=(d.site_xpos[self.sites[0],:2]+d.site_xpos[self.sites[1],:2])*.5
            dx,dy=d.subtree_com[self.trunk,:2]-center
            fore=r[0]*dx+r[3]*dy
            ankle=max(-.65,min(.65,p[4]+p[5]*pitch+p[6]*d.qvel[4]+p[7]*speed+10*fore))
            hip_fix=max(-.30,min(.30,9*fore))
            cmd[2]+=hip_fix
            cmd[11]-=hip_fix
            cmd[4]+=ankle
            cmd[13]-=ankle
            lateral=max(-.28,min(.28,p[10]*roll+.025*d.qvel[3]))
            cmd[1]+=lateral
            cmd[10]+=lateral
            if k>=warm:
                if capture is not None:
                    capture(self,k-warm)
                rows.append([t[k],self.sole_height(0),self.sole_height(1),d.qpos[2],
                             d.qpos[14]-self.home[7],d.qpos[15]-self.home[8],roll,
                             math.atan2(r[3],r[0]),d.qpos[10],d.qpos[19]])
                if measure_feet:
                    rows[-1].extend(self.measured_shoes(rows[-1][7]))
            if performance is not None:
                cmd=performance.command(self,k,cmd)
            self.step(np.clip(cmd,*self.limits))
            if d.xmat[self.trunk,8]<.65 or d.qpos[2]<.061 or not np.isfinite(d.qpos).all():
                return np.asarray(rows).reshape(-1,14 if measure_feet else 10),False
        return np.asarray(rows),True

    def reward(self, rows, complete):
        if not len(rows):
            return -30.
        # 目标抬脚最多 27 mm。重点检查每侧该抬时抬起、该支撑时贴地；
        # 抬脚帧权重更高，避免仅靠站稳拿高分。比较的是碰撞体实际离地高度。
        ref=self.motion[:len(rows)]
        feet=np.maximum(0,rows[:,1:3])/.027
        diff=np.abs(feet-ref[:,:2])
        foot_loss=np.mean(np.minimum(diff,2)*(1+4*ref[:,:2]))
        # 身体起伏、头部扫视和侧倾，以及相对于开场的转身幅度分别跟踪。
        # 人体转身在此映射为较小的机身扭转。控制时不锁基座，摔倒会终止本次训练样本。
        dip_error=np.mean(abs((self.z0-rows[:,3])/.022-ref[:,2]))
        head_error=np.mean(abs(rows[:,4]-.9*ref[:,6])+abs(rows[:,5]-.50*ref[:,7]))
        turn_error=np.mean(np.minimum(1.,abs(np.unwrap(rows[:,7])-rows[0,7]+.30*(ref[:,8]-ref[0,8]))))
        fraction=len(rows)/len(self.time)
        # 每个参考峰各自占一份分数。提前或滞后最多 4 帧（80 ms），同侧实测离地 18 mm 得满分。
        # 分母使用整段参考事件总数，所以只完成开头的动作无法拿到整段抬脚奖励。
        hits=[]
        for side,peaks in enumerate(self.peaks):
            for i in peaks:
                window=rows[max(0,i-4):i+5,side+1]
                hits.append(np.clip(window.max()/.018,0,1) if len(window) else 0.)
        event_score=float(np.mean(hits)) if hits else 0.
        # 误差按完成比例积分，否则尽早摔倒的候选反而能避开困难动作的扣分。
        return fraction*(100-12*foot_loss-3*dip_error-3*head_error-1.4*turn_error)+12*complete+35*event_score


def summarize(bot, rows, complete):
    result=dict(completed=bool(complete),seconds=round(len(rows)*DT,3),
                reward=round(float(bot.reward(rows,complete)),3))
    for col,name in enumerate(("left","right")):
        peaks=find_peaks(bot.motion[:,col],height=.38,prominence=.23,distance=10)[0]
        actual=rows[:,1+col]*1000
        robot_peaks=find_peaks(actual,height=8,prominence=4,distance=8)[0]
        # 按时间差排序做一对一配对。一个机器人峰只能解释同侧的一个参考峰。
        pairs=sorted((abs(int(x)-int(y)),int(x),int(y)) for x in peaks for y in robot_peaks
                     if abs(int(x)-int(y))<=8)
        used,matched=set(),set()
        errors=[]
        for delta,x,y in pairs:
            if x not in used and y not in matched:
                used.add(x)
                matched.add(y)
                errors.append(delta*DT*1000)
        result[name]=dict(reference_lifts=len(peaks),robot_lifts=len(robot_peaks),
                          matched_within_160ms=len(used),median_matched_error_ms=float(np.median(errors)) if errors else None,
                          max_clearance_mm=round(float(actual.max()),1) if len(actual) else None)
    return result


def init(reference):
    global robot
    robot=Imitation(reference)


def trial(job):
    params,seed=job
    rows,ok=robot.simulate(params,seed)
    return robot.reward(rows,ok)


def refine_trial(job):
    params,seed,event=job
    rows,ok=robot.simulate(params,seed)
    idx,side=robot.events[event]
    window=rows[max(0,idx-4):idx+5]
    local=0.
    if len(window):
        # 足底离地 16 mm 且对侧仍接地得满分。时间取原片抬脚峰前后 80 ms。
        local=np.clip((window[:,1+side]-.6*np.maximum(0,window[:,2-side])).max()/.016,0,1)
    return 140*ok+45*local+robot.reward(rows,ok)


def refine_events(reference,out,workers):
    saved=json.loads((out/"policy.json").read_text())
    bot=Imitation(reference)
    base=np.array([saved["parameters"][name] for name in NAMES])
    defaults=np.tile([1.,0.,0.,0.,.12,.065],(len(bot.events),1))
    if bot.events and saved.get("event_adjustments"):
        previous=np.array(saved["event_adjustments"])
        defaults[:,:previous.shape[1]]=previous
    current=np.r_[base,defaults.ravel()]
    rng=np.random.default_rng(61720)
    with mp.get_context("spawn").Pool(workers,initializer=init,initargs=(reference,)) as pool:
        for e,(idx,side) in enumerate(bot.events):
            cut=slice(len(base)+6*e,len(base)+6*(e+1))
            pop=np.tile(current,(112,1))
            low=np.array([.62,-.15,-1.05,-1.05,.075,-.03])
            high=np.array([3.25,.10,1.05,.82,.215,.26])
            pop[1:80,cut]=rng.uniform(low,high,size=(79,6))
            pop[80:,cut]=np.clip(current[cut]+rng.normal(size=(32,6))*(high-low)*.14,low,high)
            raw=np.array(pool.map(refine_trial,[(p,s,e) for p in pop for s in (411,512)])).reshape(-1,2)
            top=np.argsort(.65*raw.min(1)+.35*raw.mean(1))[-9:]
            finalists=np.vstack((current,pop[top]))
            seeds=(411,512,613,714,815,916)
            checks=np.array(pool.map(refine_trial,[(p,s,e) for p in finalists for s in seeds])).reshape(-1,len(seeds))
            current=finalists[np.argmax(.65*checks.min(1)+.35*checks.mean(1))]
            print(f"refined {e+1}/{len(bot.events)} at {idx*DT:.2f}s",flush=True)
    saved["event_adjustments"]=current[len(base):].reshape(-1,6).tolist()
    saved["event_fields"]=["lift_gain","lead_seconds","weight_shift","support_bend","half_width_seconds","load_lead_seconds"]
    saved.pop("pivot",None)
    saved.pop("pivot_window_seconds",None)
    saved.pop("accents",None)
    (out/"policy.json").write_text(json.dumps(saved,indent=2))
    evaluate(bot,current,out)


def evaluate(bot,params,out,pivot=None,accents=None):
    reports={}
    for seed in (901,902,903,904,905):
        rows,ok=bot.simulate(params,seed,pivot=pivot,accents=accents)
        reports[seed]=summarize(bot,rows,ok)
        if bot.turn and ok:
            reports[seed]["turn_degrees"]=round(float(np.degrees(turn_angle(bot,rows))),1)
    (out/"evaluation.json").write_text(json.dumps(reports,indent=2))
    print(json.dumps(reports),flush=True)


def turn_angle(bot,rows):
    start,end,direction=bot.turn
    yaw=np.unwrap(rows[:,7])
    a,b=np.searchsorted(rows[:,0],[start,end])
    return direction*(yaw[min(b,len(yaw)-1)]-yaw[min(a,len(yaw)-1)])


def pivot_trial(job):
    weights,pivot,seed=job
    rows,ok=robot.simulate(weights,seed,pivot=pivot)
    score=robot.reward(rows,ok)
    if not ok:
        return score-200
    # 既要往视频的方向转，也要控制转动过程中的相位误差。奖励的位姿来自实测躯干航向。
    start,end,direction=robot.turn
    a,b=np.searchsorted(rows[:,0],[start,end])
    yaw=np.unwrap(rows[:,7])
    reference=robot.facing[a:b]-robot.facing[a]
    tracking=np.mean(np.minimum(np.pi,abs((yaw[a:b]-yaw[a])-reference)))
    return score+12*min(2*np.pi,turn_angle(robot,rows))-3*tracking


def refine_turn(reference,out,workers):
    saved=json.loads((out/"policy.json").read_text())
    bot=Imitation(reference)
    if bot.turn is None:
        print("参考视频没有检测到超过半圈的连续转身。")
        return
    weights=np.r_[[saved["parameters"][n] for n in NAMES],np.asarray(saved.get("event_adjustments",[])).ravel()]
    rng=np.random.default_rng(13714)
    baseline=[0.,0.,0.,1.,0.,2.]
    parents=[baseline]
    archive=[baseline]
    low=np.array([-.65,0.,-.50,.80,-np.pi,1.])
    high=np.array([.65,2.45,.50,2.20,np.pi,5.])
    with mp.get_context("spawn").Pool(workers,initializer=init,initargs=(reference,)) as pool:
        for g in range(5):
            pop=list(parents)
            while len(pop)<56:
                if not g or len(pop)%4==0:
                    pop.append(rng.uniform(low,high))
                else:
                    pop.append(np.clip(parents[len(pop)%len(parents)]+rng.normal(size=6)*(high-low)*.12,low,high))
            scores=np.array(pool.map(pivot_trial,[(weights,p,s) for p in pop for s in (221,332)])).reshape(-1,2)
            top=np.argsort(.6*scores.min(1)+.4*scores.mean(1))[-5:]
            parents=[pop[i] for i in top]
            archive.extend(parents[-2:])
            print(f"pivot generation {g+1}",flush=True)
        seeds=(221,332,443,554,665,776)
        scores=np.array(pool.map(pivot_trial,[(weights,p,s) for p in archive for s in seeds])).reshape(-1,len(seeds))
        idx=np.argmax(.75*scores.min(1)+.25*scores.mean(1))
    chosen=np.array(archive[idx])
    saved["pivot"]=chosen.tolist()
    saved["pivot_window_seconds"]=list(bot.turn[:2])
    saved.pop("accents",None)
    (out/"policy.json").write_text(json.dumps(saved,indent=2))
    evaluate(bot,weights,out,chosen)


def accent_trial(job):
    weights,pivot,accents,seed,event=job
    rows,ok=robot.simulate(weights,seed,pivot=pivot,accents=accents)
    if not ok:
        return -100+len(rows)*DT
    hits=[]
    for tick,side in robot.events:
        trace=rows[:,1+side]
        peaks=find_peaks(trace,height=.003,prominence=.003,distance=7)[0]
        near=peaks[abs(peaks-tick)<=8]
        value=0.
        for i in near:
            height=max(0.,trace[i]-.35*max(0.,rows[i,2-side]))
            value=max(value,min(1.,height/.014)*(1-.18*abs(tick-i)/8))
        hits.append(value)
    return 65*np.mean(hits)+35*hits[event]+.10*robot.reward(rows,ok)


def refine_accents(reference,out,workers):
    saved=json.loads((out/"policy.json").read_text())
    bot=Imitation(reference)
    weights=np.r_[[saved["parameters"][n] for n in NAMES],np.asarray(saved.get("event_adjustments",[])).ravel()]
    pivot=saved.get("pivot")
    current=np.zeros((len(bot.events),5))
    rng=np.random.default_rng(17281)
    low=np.array([-.65,-.45,-.43,-.60,-.04])
    high=np.array([.78,.85,.43,.60,.15])
    with mp.get_context("spawn").Pool(workers,initializer=init,initargs=(reference,)) as pool:
        for e in range(len(bot.events)-1,-1,-1):
            pop=np.tile(current,(88,1,1))
            pop[1:,e]=rng.uniform(low,high,size=(87,5))
            raw=np.array(pool.map(accent_trial,[(weights,pivot,p,3201,e) for p in pop]))
            top=np.argsort(raw)[-12:]
            candidates=np.concatenate(([current],pop[top]))
            seeds=(3201,3202,3203,3204,3205)
            scores=np.array(pool.map(accent_trial,[(weights,pivot,p,s,e) for p in candidates for s in seeds])).reshape(-1,len(seeds))
            current=candidates[np.argmax(.65*scores.min(1)+.35*scores.mean(1))]
            print(f"leg accents {len(bot.events)-e}/{len(bot.events)}",flush=True)
    saved["accents"]=current.tolist()
    (out/"policy.json").write_text(json.dumps(saved,indent=2))
    select_accents(reference,out,workers)


def sequence_trial(job):
    weights,pivot,accents,seed=job
    rows,ok=robot.simulate(weights,seed,pivot=pivot,accents=accents)
    if not ok:
        return -100+len(rows)*DT
    report=summarize(robot,rows,ok)
    matched=sum(report[side]["matched_within_160ms"] for side in ("left","right"))
    return 9*matched+.2*report["reward"]


def select_accents(reference,out,workers):
    # 单个动作练好后一起减小或保留各自的幅度。按全段对拍数和稳定性复选，避免上一个落脚破坏下一步。
    saved=json.loads((out/"policy.json").read_text())
    weights=np.r_[[saved["parameters"][n] for n in NAMES],np.asarray(saved.get("event_adjustments",[])).ravel()]
    pivot=saved.get("pivot")
    fixed=np.asarray(saved["accents"]).reshape(-1,5)
    rng=np.random.default_rng(7628)
    candidates=[fixed.copy(),np.zeros_like(fixed)]
    for i in range(46):
        p=fixed.copy()
        strength=rng.uniform(.28,1.08,len(p)) if i>=8 else np.full(len(p),.30+.10*i)
        p[:,:4]*=strength[:,None]
        candidates.append(p)
    with mp.get_context("spawn").Pool(workers,initializer=init,initargs=(reference,)) as pool:
        def rank(group,seeds):
            v=np.array(pool.map(sequence_trial,[(weights,pivot,p,s) for p in group for s in seeds])).reshape(-1,len(seeds))
            return .50*v.min(1)+.50*v.mean(1)
        order=np.argsort(rank(candidates,(7010,7011,7012,7013)))
        finalists=[fixed,*[candidates[i] for i in order[-8:]]]
        winner=finalists[np.argmax(rank(finalists,(7010,7011,7012,7013,7020,7021,7022,7023,7024,7025)))]
    saved["accents"]=winner.tolist()
    (out/"policy.json").write_text(json.dumps(saved,indent=2))
    evaluate(Imitation(reference),weights,out,pivot,winner)


def train(reference, out, generations, workers):
    rng=np.random.default_rng(20261201)
    out.mkdir(parents=True,exist_ok=True)
    mean=INITIAL.copy()
    width=SPREAD.copy()
    history=[]
    archive=[mean.copy()]
    with mp.get_context("spawn").Pool(workers,initializer=init,initargs=(reference,)) as pool:
        for g in range(generations):
            pop=np.clip(mean+rng.normal(size=(26,len(mean)))*width,LOW,HIGH)
            pop[0],pop[1],pop[2]=mean,archive[-1],INITIAL
            seed=(428,539,641)[g%3]
            scores=np.array(pool.map(trial,[(p,seed) for p in pop]))
            elite=pop[np.argsort(scores)[-5:]]
            mean=.8*elite.mean(0)+.2*mean
            width=np.maximum(.75*elite.std(0)+.25*width,SPREAD*.22)
            archive.append(elite[-1].copy())
            history.append(round(float(scores.max()),3))
            print(f"generation {g+1}: {history[-1]}",flush=True)
        scores=np.array(pool.map(trial,[(p,s) for p in archive for s in (1501,1502,1503)])).reshape(-1,3)
    best=archive[np.argmax(.65*scores.min(1)+.35*scores.mean(1))]
    (out/"policy.json").write_text(json.dumps(dict(parameters=dict(zip(NAMES,best)),
                          history=history,selection_scores=scores.tolist()),indent=2))
    evaluate(Imitation(reference),best,out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--generations",type=int,default=16)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--refine-events",action="store_true",help="在已有策略上逐个训练视频中的抬脚事件")
    parser.add_argument("--refine-turn",action="store_true",help="拟合视频中幅度最大的转身")
    parser.add_argument("--refine-legs",action="store_true",help="逐个改善同侧足底实际离地峰的高度和时差")
    args=parser.parse_args()
    if args.refine_legs:
        refine_accents(args.reference,args.output,args.workers)
    elif args.refine_turn:
        refine_turn(args.reference,args.output,args.workers)
    elif args.refine_events:
        refine_events(args.reference,args.output,args.workers)
    else:
        train(args.reference,args.output,args.generations,args.workers)
