"""把视频中的连续换重和转身接入已有舞步，在同一自由基座仿真中训练和评估。"""
import argparse
import hashlib
import json
import multiprocessing as mp
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from video_imitation import DT, NAMES, Imitation, summarize, turn_angle


def smooth(x):
    x = np.clip(x, 0, 1)
    return x*x*(3-2*x)


class VideoPerformance:
    def __init__(self, reference, model):
        self.reference=reference
        self.shoes=None
        with np.load(reference) as source:
            if "gestures" not in source:
                raise ValueError("请先用当前版本的 video_reference.py 从原片提取含手势和换重的参考轨迹")
            self.gestures = source["gestures"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        metadata = self.session.get_modelmeta().custom_metadata_map
        if "projected_gravity" not in metadata.get("observation_names","") or self.session.get_inputs()[0].shape[-1] != 61:
            raise ValueError("此控制器需要带重力观测的 61 维 MicroDuck 步态策略")
        self.config = {}

    def prepare(self, bot, t, targets):
        self.track_shoes="footwork" in self.config
        if self.track_shoes:
            if self.shoes is None:
                from video_footwork import ShoeTrack
                self.shoes=ShoeTrack(self.reference)
            self.shoes.prepare(bot,t,self.config["footwork"])
        sample = lambda values: np.interp(t+.06,bot.time,values)
        hands, opening, balance, width = self.gestures.T
        shift = np.clip(sample(balance)*2.6,-1,1)
        dip = sample(bot.motion[:,2])
        raised = np.clip(sample(hands)+.35,-.75,.75)
        # 起手仍用上一阶段学会的连续换脚。其余时间把手势开合和支撑重心映射到屈膝、髋外展及头颈。
        # 转身交接处渐退，避免静态双支撑指令与正在转动的支撑脚争夺控制权。
        gate = smooth((t-2.95)/.50)
        if bot.turn:
            start,end,direction = bot.turn
            gate *= 1-smooth((t-start+.65)/.50)*smooth((end+.60-t)/.50)
        deep, lateral, roll, neck, open_legs, sweep = self.config["style"]
        for hip, sign in ((2,1),(11,-1)):
            bend = gate*(deep*(dip-.24)+sign*lateral*shift)
            targets[:,hip:hip+3] += bend[:,None]*bot.squat[hip:hip+3]
            targets[:,hip-1] += gate*(roll*shift-sign*open_legs*np.clip(sample(width)-.36,-.3,.8))
        targets[:,5] += gate*neck*raised
        targets[:,6] -= gate*neck*(raised-.30*dip)
        targets[:,7] += gate*sweep*(sample(opening)-.42)*sample(bot.motion[:,6])
        targets[:,8] += .24*gate*shift
        self.mix=np.zeros(len(t))
        self.last=np.zeros(14)
        self.start_heading=None
        if not bot.turn or self.config["turn"] is None:
            return
        cap, advance, release, feed, gain, linear, vx, vy, head_mix = self.config["turn"]
        look, pulse_lead, self.leg_accent, self.lateral_accent, entry_shift, cap_delta, vx_delta = self.config.get(
            "phrasing",[.06,0.,0.,0.,0.,0.,0.])
        advance+=entry_shift
        cap+=cap_delta
        vx+=vx_delta
        # 转身时双脚也在换重。这里单独校准步态起始拍与脚部指令的提前量，
        # 不改变原片时间轴或评估中的换脚时刻。
        clock=self.config.get("footwork",{}).get("turn_clock")
        if clock is not None:
            entry,preview,pulse,forward,side,limit=clock
            advance+=entry
            look+=preview
            pulse_lead+=pulse
            vx+=forward
            vy+=side
            cap+=limit
        self.beats=np.column_stack([np.interp(t+pulse_lead,bot.time,col) for col in bot.pulses.T])
        self.cap,self.feed,self.gain,self.vx,self.vy,self.head_mix=cap,feed,gain,vx,vy,head_mix
        extra,blend,self.brake_gain,ankle_trim,hip_trim,settle_depth=self.config.get("landing",[0.,.25,0.,0.,0.,0.])
        self.brake=smooth((t-end-.025)/.32)
        self.mix=smooth((t-start+advance+.18)/.18)*smooth((end+release+extra+blend-t)/blend)
        # 转完的角动量仍在。先用步态减速，换到双支撑的一小段通过髋、踝和膝接住重心，再逐步撤去修正。
        settle=smooth((t-end-.025)/.28)*smooth((end+1.45-t)/.48)
        for hip,sign in ((2,1),(11,-1)):
            targets[:,hip:hip+3]+=settle_depth*settle[:,None]*bot.squat[hip:hip+3]
            targets[:,hip]+=sign*hip_trim*settle
            targets[:,hip+2]+=sign*ankle_trim*settle
        self.direction=direction
        yaw=gaussian_filter1d(bot.facing,4)
        # 瞄准视频实际的累计角度。混入匀速参考，在人转得最快的几帧前先迈步，给小舵机留出加速时间。
        angle = np.interp(t+look,bot.time,yaw)
        linear_angle = np.interp(t,[start-advance*.65,end+release*.50],
                                 np.interp([start-advance*.65,end+release*.50],bot.time,yaw))
        self.goal = (1-linear)*angle+linear*linear_angle
        self.rate = np.gradient(self.goal,DT)
        self.motion_command=np.zeros(13)
        self.sensor=bot.d.sensor("imu_ang_vel").id
        self.sensor_start=bot.m.sensor_adr[self.sensor]

    def command(self,bot,k,original):
        if self.mix[k]<=0:
            if self.track_shoes:
                original=self.shoes.command(k,original)
            self.last=original-bot.home
            return original
        d=bot.d
        r=d.xmat[bot.trunk]
        heading=np.arctan2(r[3],r[0])
        if self.start_heading is None:
            self.start_heading=self.goal[k]
            self.previous_heading=heading
            self.rotation=0.
        self.rotation+=(heading-self.previous_heading+np.pi)%(2*np.pi)-np.pi
        self.previous_heading=heading
        error=self.goal[k]-self.start_heading-self.rotation
        cmd=self.motion_command
        left,right=self.beats[k]
        cmd[:3]=[self.vx,self.vy+self.lateral_accent*(left-right),
                 np.clip(self.feed*self.rate[k]+self.gain*error,-self.cap,self.cap)]
        braking=self.brake[k]*self.brake_gain
        cmd[0]-=braking*(r[0]*d.qvel[0]+r[3]*d.qvel[1])
        cmd[2]*=1-braking
        cmd[3:7]=np.clip((original-bot.home)[5:9],[-.7,-.65,-.95,-.30],[.7,.65,.95,.30])
        # 输入依次为陀螺仪、机身系重力方向、14 个关节位置与速度、上一步动作、13 维指令。
        # 网络只提供关节目标。BAM 和 MuJoCo 在原来的电机及地面接触条件下执行，不直接写入航向。
        obs=np.concatenate((d.sensordata[self.sensor_start:self.sensor_start+3],-r[6:9],
                            d.qpos[7:]-bot.home,d.qvel[6:],self.last,cmd)).astype(np.float32)
        action=self.session.run(None,{self.input:obs[None,:]})[0][0]
        joint=bot.home+action
        # 在参考抬脚前调整侧向速度，并对摆动侧叠加一次短屈膝。步态网络继续处理另侧落地和平衡。
        for hip,pulse in ((2,left),(11,right)):
            joint[hip:hip+3]+=self.leg_accent*pulse*bot.squat[hip:hip+3]
        joint[5:9]+=(original[5:9]-joint[5:9])*self.head_mix
        target=original+(joint-original)*self.mix[k]
        if self.track_shoes:
            target=self.shoes.command(k,target)
        self.last=np.clip(target,*bot.limits)-bot.home
        return target


def load_performance(reference, folder, settings):
    path=folder/settings["model_file"]
    if hashlib.sha256(path.read_bytes()).hexdigest()!=settings["model_sha256"]:
        raise ValueError("步态网络与训练时的 SHA-256 不一致")
    controller=VideoPerformance(reference,path)
    controller.config=settings
    return controller


def initialize(reference,model,policy):
    global bot,ctrl,base,weights
    bot=Imitation(reference)
    ctrl=VideoPerformance(reference,model)
    base=policy
    weights=np.r_[[base["parameters"][n] for n in NAMES],np.ravel(base["event_adjustments"])]


def run(settings,seed):
    ctrl.config=settings
    accents=np.array(base["accents"]).copy()
    accents[:,:4]*=np.asarray(settings.get("accent_scale",np.ones(len(accents))))[:,None]
    return bot.simulate(weights,seed,pivot=base["pivot"],accents=accents,performance=ctrl)


def performance_metrics(bot,rows):
    # 在相同时间窗口比较两版。航向相对窗口起点展开，跨过 ±180° 时仍会正确累计。
    t=rows[:,0]
    mask=(t>=3.2)&(t<12.3)
    if len(rows)<3:
        return {}
    if mask.sum()<3:
        mask=np.ones(len(rows),dtype=bool)
    z=rows[mask,3]
    height_ref=bot.motion[:len(rows),2][mask]
    correlation=np.corrcoef(-z,height_ref)[0,1] if min(np.std(z),np.std(height_ref))>1e-8 else 0.
    result={"middle_bounce_mm":round(float(1000*np.ptp(np.percentile(z,[5,95]))),2),
            "middle_dip_correlation":round(float(correlation),3)}
    if not bot.turn or t[-1]<bot.turn[1]:
        return result
    a,b=np.searchsorted(t,bot.turn[:2])
    yaw=np.unwrap(rows[:,7])
    gap=(yaw[a:b]-yaw[a])-(bot.facing[a:b]-bot.facing[a])
    result.update(turn_degrees=round(float(np.degrees(turn_angle(bot,rows))),1),
                  source_turn_degrees=round(float(np.degrees(abs(bot.facing[b]-bot.facing[a]))),1),
                  turn_tracking_mae_deg=round(float(np.degrees(np.mean(abs(gap)))),1))
    return result


def trial(job):
    settings,seed=job
    rows,ok=run(settings,seed)
    if not ok or len(rows)<3:
        return -160+len(rows)*DT
    more=performance_metrics(bot,rows)
    report=summarize(bot,rows,ok)
    hits=sum(report[s]["matched_within_160ms"] for s in ("left","right"))
    extra=sum(report[s]["robot_lifts"]-report[s]["matched_within_160ms"] for s in ("left","right"))
    timing_bonus=0.
    if "phrasing" in settings:
        timing_bonus=hits
        for side in (0,1):
            peaks=find_peaks(rows[:,1+side],height=.008,prominence=.004,distance=8)[0]
            if len(peaks):
                timing_bonus+=1.7*sum(np.exp(-min(abs(peaks-i))*DT/.09) for i in bot.peaks[side])
    # 有限奖励促使策略接近真人转角；转过头、过早转或拖到最后才转均会损失分数。
    turn=0.
    if "source_turn_degrees" in more:
        turn=42*(1-min(1.5,abs(more["turn_degrees"]-more["source_turn_degrees"])/210))
        turn-=.24*more["turn_tracking_mae_deg"]
    # 屈膝幅度须和视频的屈膝时序一致。单纯制造大幅晃动无法得满分。
    bounce=min(more["middle_bounce_mm"]/20,1.2)*max(0.,more["middle_dip_correlation"])
    return turn+5.5*hits+timing_bonus-.65*extra+13*bounce+.10*report["reward"]


def ranked(pool,group,seeds):
    scores=np.array(pool.map(trial,[(p,s) for p in group for s in seeds])).reshape(len(group),-1)
    return .50*scores.min(1)+.50*scores.mean(1)


def opening_trial(job):
    shapes,accents,settings,seed,event,limit=job
    ctrl.config=settings
    p=np.r_[weights[:len(NAMES)],shapes.ravel()]
    act=accents.copy()
    act[:,:4]*=np.asarray(settings["accent_scale"])[:,None]
    rows,ok=bot.simulate(p,seed,pivot=base["pivot"],accents=act,performance=ctrl,stop_after=limit)
    if not ok:
        return -130+len(rows)*DT
    peaks=[find_peaks(rows[:,s+1],height=.002,prominence=.0025,distance=8)[0] for s in (0,1)]
    merits=[]
    for tick,side in bot.events:
        if tick+8>=limit:
            break
        best=0.
        for k in peaks[side][abs(peaks[side]-tick)<=8]:
            # 按同侧实测峰值和时差计分。在最高点对侧仍承重，且落脚后还能稳稳接下一拍才有优势。
            h=rows[k,side+1]-.45*max(0.,rows[k,2-side])
            grade=min(1.,max(0.,h)/.016)*(1-.35*abs(k-tick)/8)
            if rows[k,side+1]>=.008:
                grade+=.40
            best=max(best,grade)
        merits.append(best)
    return 10*sum(merits)+12*merits[event]


def refine_opening(pool,policy,settings,reference,rng):
    shapes=np.asarray(policy["event_adjustments"]).copy()
    accents=np.asarray(policy["accents"]).copy()
    sample=Imitation(reference)
    # 第一个换脚组合之后出现长停顿，就在该处结束短段训练。再多跑 1.4 秒检验能否稳住。
    if not sample.events:
        return
    times=np.array([tick*DT for tick,_ in sample.events])
    gaps=np.flatnonzero(np.diff(times)>1.3)
    count=int(gaps[0]+1) if len(gaps) else min(4,len(times))
    limit=min(len(sample.time),round((times[count-1]+1.4)/DT))
    low=np.array([.55,-.16,-1.05,-1.05,.064,-.04,-.70,-.48,-.50,-.65,-.07])
    high=np.array([3.45,.14,1.05,.9,.23,.27,.85,1.,.50,.68,.18])
    for step in range(count):
        anchor=np.r_[shapes[step],accents[step]]
        values=[anchor]
        for i in range(95):
            values.append(rng.uniform(low,high) if i%4==0 else
                          np.clip(anchor+rng.normal(size=len(low))*(high-low)*(.10 if i%2 else .25),low,high))
        group=[]
        for v in values:
            sh,ac=shapes.copy(),accents.copy()
            sh[step],ac[step]=v[:6],v[6:]
            group.append((sh,ac))
        def rank(group,seeds):
            jobs=[(sh,ac,settings,s,step,limit) for sh,ac in group for s in seeds]
            scores=np.asarray(pool.map(opening_trial,jobs)).reshape(-1,len(seeds))
            return .60*scores.min(1)+.40*scores.mean(1)
        order=np.argsort(rank(group,(2151,2152,2153)))[-10:]
        finalists=[group[0],*[group[i] for i in order]]
        chosen=np.argmax(rank(finalists,(2151,2152,2153,4861,4862,4863,4864,7171,7172,7173)))
        shapes,accents=finalists[chosen]
        print("opening",step+1,"of",count,flush=True)
    policy["event_adjustments"]=shapes.tolist()
    policy["accents"]=accents.tolist()


def search(pool,settings,field,low,high,rounds,rng):
    parents=[settings]
    archive=[settings]
    low,high=np.array(low),np.array(high)
    initial=np.asarray(settings[field])
    for g in range(rounds):
        group=list(parents)
        while len(group)<42:
            i=len(group)
            if i%6==0 or (not g and i%2==0):
                theta=rng.uniform(low,high)
            else:
                anchor=np.asarray(parents[i%len(parents)][field]) if g else initial
                theta=np.clip(anchor+rng.normal(size=len(low))*(high-low)*(.18 if g<3 else .09),low,high)
            group.append(dict(settings,**{field:theta.tolist()}))
        # 同一轮候选面对同样的初始扰动；跨轮使用不同扰动，复选另加整段仿真种子。
        scores=ranked(pool,group,(2211+g%3,3471+g%2))
        order=np.argsort(scores)[-5:]
        parents=[group[i] for i in order]
        archive.extend(parents[-2:])
        print(field,g+1,round(float(scores.max()),2),flush=True)
    rank=ranked(pool,archive,(2211,2212,3471,3472,4291,4292,5391,5392))
    return archive[int(np.argmax(rank))]


def train(reference,source,model,out,stage,workers):
    out.mkdir(parents=True,exist_ok=True)
    filename=out/"policy.json"
    policy=json.loads((filename if filename.exists() else source).read_text())
    settings=policy.get("performance",dict(turn=[6.,.28,.12,1.8,2.4,.66,.02,0.,.22],
                                          style=[0.,0.,0.,0.,0.,0.]))
    settings["model_file"]="walking.onnx"
    settings["model_sha256"]=hashlib.sha256(model.read_bytes()).hexdigest()
    settings.setdefault("accent_scale",[1.]*len(policy["accents"]))
    if model.resolve()!=(out/settings["model_file"]).resolve():
        shutil.copyfile(model,out/settings["model_file"])
    rng=np.random.default_rng({"turn":8452,"style":2962,"accents":32519,"opening":61023,"timing":21442,"landing":12718}[stage])
    with mp.get_context("spawn").Pool(workers,initializer=initialize,initargs=(reference,model,policy)) as pool:
        if stage=="turn":
            settings=search(pool,settings,"turn",[3.7,.04,-.10,.9,.4,.05,-.10,-.10,0.],
                            [7.8,.68,.43,3.2,4.,1.,.17,.10,.65],7,rng)
        elif stage=="style":
            settings=search(pool,settings,"style",[.40,-.8,-.36,.15,-.23,.10],
                            [2.05,.8,.36,.83,.23,.95],6,rng)
        elif stage=="opening":
            refine_opening(pool,policy,settings,reference,rng)
        elif stage=="timing":
            settings.setdefault("phrasing",[.06,0.,0.,0.,0.,0.,0.])
            settings=search(pool,settings,"phrasing",[.0,-.10,-.2,-.38,-.25,-1.65,-.18],
                            [.32,.17,1.5,.38,.35,2.0,.18],8,rng)
        elif stage=="landing":
            settings.setdefault("landing",[0.,.25,0.,0.,0.,0.])
            lo=np.array([-.10,.12,0.,-.27,-.35,-.35])
            hi=np.array([.50,.65,1.,.27,.35,.95])
            group=[settings]+[dict(settings,landing=rng.uniform(lo,hi).tolist()) for _ in range(90)]
            order=np.argsort(ranked(pool,group,(23110,23111,23112,23113)))
            finalists=[settings,*[group[i] for i in order[-11:]]]
            scores=ranked(pool,finalists,tuple(range(23110,23128)))
            settings=finalists[np.argmax(scores)]
        else:
            n=len(policy["accents"])
            settings=search(pool,settings,"accent_scale",[.22]*n,[1.50]*n,5,rng)
    policy["performance"]=settings
    filename.write_text(json.dumps(policy,indent=2))
    initialize(reference,model,policy)
    for name,seeds in [("evaluation",range(901,906)),("holdout",range(12001,12006))]:
        reports={}
        for seed in seeds:
            rows,ok=run(settings,seed)
            reports[seed]={**summarize(bot,rows,ok),**performance_metrics(bot,rows)}
        (out/(name+".json")).write_text(json.dumps(reports,indent=2))
    print("Saved",filename,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("reference","source","model","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--stage",choices=("turn","style","accents","opening","timing","landing"),required=True)
    p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    train(args.reference,args.source,args.model,args.output,args.stage,args.workers)
