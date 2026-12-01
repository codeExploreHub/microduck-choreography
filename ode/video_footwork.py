"""从参考视频学习左右脚的朝向、提跟和动作时机。角度以弧度计算，在报告中换算为度。"""
import argparse
import json
import multiprocessing as mp
import shutil
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from video_imitation import DT, NAMES, Imitation, summarize


class ShoeTrack:
    def __init__(self, reference):
        with np.load(reference) as source:
            self.time=source["time"]
            self.visible=source["shoe_visible"]
            raw_yaw=source["shoe_yaw"]
            pitch=source["shoe_pitch"]
            self.lift=source["motion"][:,:2]
        if not np.all(self.visible.any(axis=0)):
            raise ValueError("视频中没有足够可见的左右鞋，无法训练脚尖朝向")
        # 人抬高小腿时脚尖可能指向身后。按鸭脚可用的髋转角缩放后限幅，不把这种姿势当作整脚转过半圈。
        self.yaw=gaussian_filter1d(np.clip(.75*raw_yaw,-.43,.43),1.4,axis=0)
        # 鞋后跟和前掌的解剖高度不同，分别扣除各侧通常着地姿势的俯仰基线。
        floor=[]
        for side in (0,1):
            grounded=self.visible[:,side] & (self.lift[:,side]<.15)
            floor.append(np.percentile(pitch[grounded if grounded.any() else self.visible[:,side],side],25))
        self.pitch=gaussian_filter1d(np.clip(.72*(pitch-floor),-.14,.43),1.2,axis=0)
        self.peaks=[find_peaks(col,height=.38,prominence=.23,distance=10)[0] for col in self.lift.T]

    def prepare(self,bot,t,settings):
        yaw_gain,common_gain,lead,rock,release,unload,weight_shift,replace=settings["motion"]
        intro,spin=settings["enable"]
        middle=np.clip((t-2.95)/.45,0,1)
        mix=intro+(1-intro)*middle
        if bot.turn:
            start,end,_=bot.turn
            window=np.clip((t-start+.65)/.38,0,1)*np.clip((end+.65-t)/.40,0,1)
            mix*=1-(1-spin)*window
        mix*=np.clip((t+.36)/.40,0,1)
        def sample(track):
            return np.column_stack([np.interp(t+lead,self.time,c) for c in track.T])
        yaw=sample(self.yaw)
        pitch=sample(self.pitch)
        common=yaw.mean(1,keepdims=True)
        desired=(yaw-common)*yaw_gain+common*common_gain
        # 两只脚分别扭动。快速转脚时允许轻微提跟和松膝，剩余的换重交给原有平衡反馈。
        # 此处只产生电机目标，是否真正转动、是否离地，随后从 MuJoCo 的足部姿态和碰撞距离测量。
        speed=np.clip(np.abs(np.gradient(yaw,DT,axis=0))/2.8,0,1)
        self.mix=mix*replace
        self.yaw_command=-mix[:,None]*desired
        self.trim=np.zeros((len(t),14))
        # 用约 0.3 秒的平滑基线分开持续的站姿和短促的扭脚。分量可以提前送入舵机，
        # 但评分使用原片的原始时间；提前太多会直接增大逐帧误差。
        heel_accent=np.zeros_like(pitch)
        if "detail" in settings:
            spread_gain,common_boost,lead_delta,heel_gain,heel_transient=settings["detail"]
            y=np.column_stack([np.interp(t+lead+lead_delta,self.time,c) for c in self.yaw.T])
            h=np.column_stack([np.interp(t+lead+lead_delta,self.time,c) for c in self.pitch.T])
            active=mix*np.clip((t-3.30)/.36,0,1)
            mean=y.mean(1,keepdims=True)
            self.yaw_command-=active[:,None]*(spread_gain*(y-mean)+common_boost*mean)
            heel_accent=active[:,None]*(heel_gain*h+heel_transient*(h-gaussian_filter1d(h,7,axis=0)))
        if "articulation" in settings:
            strength,shared,rock_gain,offset,release_trim=settings["articulation"]
            # 快步起手和整圈转身已有各自的平衡策略。将额外的髋转角与提跟控制
            # 平滑接入中间的站立扭脚组合，给换脚转身预留重新站稳的时间。
            active=mix*np.clip((t-3.30)/.4,0,1)
            if bot.turn:
                active*=np.clip((bot.turn[0]-1.0-t)/.55,0,1)
            # 接近清晰的抬脚峰时先交还换重控制；贴地扭脚的修正主要用于相邻峰之间。
            for peaks in self.peaks:
                for peak in peaks:
                    active*=np.clip((abs(t-self.time[peak])-.38)/.32,0,1)
            self.yaw_command-=active[:,None]*(strength*(yaw-common)+shared*common)
            heel_accent+=active[:,None]*(rock_gain*pitch+offset+release_trim*speed)
        for s,(hip,sign) in enumerate(((2,1),(11,-1))):
            flex=mix*(unload*speed[:,s]+.35*unload*np.maximum(pitch[:,s],0))
            self.trim[:,hip:hip+3]+=flex[:,None]*bot.squat[hip:hip+3]
            self.trim[:,hip+2]+=sign*mix*(rock*pitch[:,s]+release*speed[:,s])
            self.trim[:,hip+2]+=sign*heel_accent[:,s]
            self.trim[:,hip-1]+=mix*weight_shift*(speed[:,0]-speed[:,1])
        if bot.turn and "entry_step" in settings:
            entry=min(bot.events,key=lambda e:abs(self.time[e[0]]-bot.turn[0]),default=None)
            if entry and abs(self.time[entry[0]]-bot.turn[0])<.65:
                tick,side=entry
                hip,sign=((2,1),(11,-1))[side]
                lead,width,bend,reach,shift=settings["entry_step"]
                phase=t-self.time[tick]+lead
                swing=np.cos(.5*np.pi*np.clip(phase/width,-1,1))**2
                load=np.cos(.5*np.pi*np.clip((phase+.08)/(width+.065),-1,1))**2
                self.trim[:,hip:hip+3]+=bend*swing[:,None]*bot.squat[hip:hip+3]
                self.trim[:,hip]-=sign*reach*swing
                self.trim[:,hip+2]+=sign*reach*swing
                for roll in (1,10):
                    self.trim[:,roll]+=sign*shift*load

    def command(self,k,target):
        result=target+self.trim[k]
        result[0]=(1-self.mix[k])*target[0]+self.yaw_command[k,0]
        result[9]=(1-self.mix[k])*target[9]+self.yaw_command[k,1]
        return result


def bounds(trace,index,threshold):
    left=right=int(index)
    while left and trace[left-1]>threshold:
        left-=1
    while right+1<len(trace) and trace[right+1]>threshold:
        right+=1
    return left,right


def events(track,rows):
    """沿用 8 mm 离地峰和同侧 160 ms 容差，再测量抬脚、峰值、收脚三个时刻。"""
    entries=[]
    extra=0
    for side,goals in enumerate(track.peaks):
        curve=rows[:,side+1]
        peaks=find_peaks(curve,height=.008,prominence=.004,distance=8)[0]
        pairs=sorted((abs(int(j-i)),int(i),int(j)) for i in goals for j in peaks if abs(i-j)<=8)
        match={}
        used=set()
        for _,i,j in pairs:
            if i not in match and j not in used:
                match[i]=j
                used.add(j)
        extra+=len(peaks)-len(used)
        for i in goals:
            ref=track.lift[:,side]
            a,b=bounds(ref,i,max(.12,.30*ref[i]))
            row=dict(side=("left","right")[side],reference_peak_s=round(i*DT,3),
                     reference_rise_s=round(a*DT,3),reference_down_s=round(b*DT,3))
            if i in match:
                j=match[i]
                # 同一摆动周期以局部峰值的 30% 确定两端。视频给出的是相对鞋高，端点为估计值。
                x,y=bounds(curve,j,max(.003,.30*curve[j]))
                row.update(robot_peak_s=round(j*DT,3),peak_error_ms=int((j-i)*20),
                           rise_error_ms=int((x-a)*20),down_error_ms=int((y-b)*20))
            entries.append(row)
    return sorted(entries,key=lambda e:e["reference_peak_s"]),extra


def shoe_metrics(track,rows):
    n=len(rows)
    if n<8:
        return {}
    valid=track.visible[:n]
    mid=(rows[:,0]>=3.2)&(rows[:,0]<12.3)
    if mid.sum()<8:
        mid=np.ones(n,bool)
    mask=valid & mid[:,None]
    if not mask.any():
        return {}
    actual=rows[:,10:12]
    target=track.yaw[:n]
    def deg_mean(delta,selected):
        return round(float(np.degrees(abs(delta[selected]).mean())),2)
    # 两脚开合角等于左右鞋头方向之差，机身单独左右扭转无法改变此指标。
    mask_both=mask.all(1)
    spread=np.diff(actual,axis=1)[:,0]
    goal_spread=np.diff(target,axis=1)[:,0]
    data=dict(toe_yaw_mae_deg=deg_mean(actual-target,mask),
              heel_pitch_mae_deg=deg_mean(rows[:,12:14]-track.pitch[:n],mask),
              shoe_spread_mae_deg=deg_mean(spread-goal_spread,mask_both) if mask_both.any() else None)
    planted=mask & (rows[:,1:3]<=.002) & (track.lift[:n]<.15)
    if planted.any():
        data["planted_toe_yaw_mae_deg"]=deg_mean(actual-target,planted)
        data["planted_foot_samples"]=int(planted.sum())
    if mask_both.sum()>4:
        x,y=spread[mask_both],goal_spread[mask_both]
        data["spread_correlation"]=round(float(np.corrcoef(x,y)[0,1]),3) if min(x.std(),y.std())>1e-7 else 0.
        data["spread_range_deg"]=round(float(np.degrees(np.ptp(np.percentile(x,[5,95])))),2)
        data["ref_spread_range_deg"]=round(float(np.degrees(np.ptp(np.percentile(y,[5,95])))),2)
    entries,extra=events(track,rows)
    hits=[e for e in entries if "robot_peak_s" in e]
    data.update(matched=len(hits),reference_events=len(entries),unmatched_robot_peaks=extra)
    for key in ("peak","rise","down"):
        data[key+"_mae_ms"]=round(float(np.mean([abs(e[key+"_error_ms"]) for e in hits])),2) if hits else None
    return data


def initialize(reference,model,policy):
    import video_expression as expression
    global bot,controller,base,shoe
    expression.initialize(reference,model,policy)
    bot,controller=expression.bot,expression.ctrl
    base=policy
    shoe=ShoeTrack(reference)


def simulate(foot,shapes,accents,seed,stop=None,measure=True):
    controller.config=dict(base["performance"],footwork=foot)
    p=np.r_[[base["parameters"][n] for n in NAMES],np.ravel(shapes)]
    a=np.asarray(accents).copy()
    a[:,:4]*=np.asarray(controller.config["accent_scale"])[:,None]
    return bot.simulate(p,seed,pivot=base["pivot"],accents=a,performance=controller,stop_after=stop,measure_feet=measure)


def score_sample(job):
    import video_expression as expression
    foot,shapes,accents,seed,stop=job
    rows,ok=simulate(foot,shapes,accents,seed,stop)
    if not ok:
        return -180+len(rows)*DT
    stats=shoe_metrics(shoe,rows)
    spin=expression.performance_metrics(bot,rows)
    # 角度的逐帧误差与两脚开合的时序同时计分。对拍按连续时差扣分，避免满足宽容差就停止改进。
    value=65-1.35*stats["toe_yaw_mae_deg"]-.85*stats["heel_pitch_mae_deg"]-.50*stats["shoe_spread_mae_deg"]
    value+=10*stats["spread_correlation"]+4.5*stats["matched"]-.75*stats["unmatched_robot_peaks"]
    if stats["matched"]:
        value-=.09*stats["peak_mae_ms"]+.018*stats["rise_mae_ms"]+.026*stats["down_mae_ms"]
    if "turn_degrees" in spin:
        value-=.24*abs(spin["turn_degrees"]-spin["source_turn_degrees"])+.11*spin["turn_tracking_mae_deg"]
    return value


def rank(pool,group,seeds,stop=None):
    scores=np.asarray(pool.map(score_sample,[(f,s,a,seed,stop) for f,s,a in group for seed in seeds])).reshape(len(group),-1)
    return .55*scores.min(1)+.45*scores.mean(1)


def fit_swivel(pool,current,rng):
    foot,shapes,accents=current
    low=np.array([.55,.18,-.02,.15,-.12,-.15,-.18,.30])
    high=np.array([2.1,1.65,.17,1.45,.34,.57,.18,1.0])
    parents=[current]
    archive=[current]
    for g in range(6):
        group=list(parents)
        while len(group)<38:
            p=parents[len(group)%len(parents)][0]
            theta=rng.uniform(low,high) if g==0 or len(group)%5==0 else np.clip(
                p["motion"]+rng.normal(size=len(low))*(high-low)*.14,low,high)
            group.append((dict(p,motion=theta.tolist()),shapes,accents))
        top=np.argsort(rank(pool,group,(2831+g%2,3951+g%3)))[-5:]
        parents=[group[i] for i in top]
        archive.extend(parents[-2:])
        print("swivel",g+1,flush=True)
    return archive[np.argmax(rank(pool,archive,(2831,2832,3951,3952,3953,5101,5102,5103)))]


def step_trial(job):
    foot,shapes,accents,seed,which,stop=job
    rows,ok=simulate(foot,shapes,accents,seed,stop,measure=False)
    if not ok:
        return -160+len(rows)*DT
    entries,extra=events(shoe,rows)
    subtotal=0.
    for i,e in enumerate(entries):
        if e["reference_peak_s"]>(stop-5)*DT:
            break
        if "robot_peak_s" in e:
            # 以毫秒连续扣分。对峰前起脚、峰后收脚也扣分，避免训练出时间蹭到容差边缘的短促点地。
            quality=22-abs(e["peak_error_ms"])*.084-min(400,abs(e["rise_error_ms"]))* .016
            quality-=min(400,abs(e["down_error_ms"]))* .020
        else:
            quality=-8.
        subtotal+=quality*(2.1 if i==which else 1.)
    return subtotal-.6*extra


def fit_steps(pool,current,reference,rng):
    foot,shapes,accents=current
    robot=Imitation(reference)
    cutoff=robot.turn[0]-.8 if robot.turn else robot.time[-1]
    for event,(tick,side) in enumerate(robot.events):
        if tick*DT>=cutoff:
            break
        stop=min(len(robot.time),tick+95)
        if event+1<len(robot.events) and robot.events[event+1][0]<stop:
            # 第一串连续换脚一起模拟到落稳，防止只把当前拍调好、破坏下一拍。
            end=event+1
            while end+1<len(robot.events) and robot.events[end+1][0]-robot.events[end][0]<65:
                end+=1
            stop=min(len(robot.time),robot.events[end][0]+90)
        candidates=[(foot,shapes,accents)]
        for j in range(86):
            sh,ac=shapes.copy(),accents.copy()
            delay=rng.uniform(-.15,.15)
            sh[event,1]+=delay
            ac[event,4]+=delay+rng.uniform(-.04,.04)
            sh[event,4]=np.clip(sh[event,4]*rng.uniform(.76,1.60),.055,.30)
            if j%3:
                sh[event,0]=np.clip(sh[event,0]*rng.uniform(.70,1.40),.5,3.65)
                sh[event,5]+=rng.uniform(-.075,.075)
                sh[event,2]+=rng.uniform(-.18,.18)
                ac[event,0]+=rng.uniform(-.18,.18)
            candidates.append((foot,sh,ac))
        def choose(group,seeds):
            scores=np.array(pool.map(step_trial,[(f,s,a,seed,event,stop) for f,s,a in group for seed in seeds]))
            scores=scores.reshape(len(group),-1)
            return .58*scores.min(1)+.42*scores.mean(1)
        order=np.argsort(choose(candidates,(6301,6302,6303)))[-9:]
        best=[candidates[0],*[candidates[i] for i in order]]
        _,shapes,accents=best[np.argmax(choose(best,(6301,6302,6303,7214,7215,7216,8611,8612,8613)))]
        print("timed step",event+1,"at",round(tick*DT,2),flush=True)
    return foot,shapes,accents


def refine_trial(job):
    import video_expression as expression
    foot,shapes,accents,seed=job
    rows,ok=simulate(foot,shapes,accents,seed)
    if not ok:
        return -240+len(rows)*DT
    s=shoe_metrics(shoe,rows)
    spin=expression.performance_metrics(bot,rows)
    # 一个漏掉的同侧峰固定扣分，避免忽略难拍来降低平均误差。开合幅度、轨迹、左右脚尖和提跟分开计分。
    loss=17*(s["reference_events"]-s["matched"])+.65*s["unmatched_robot_peaks"]
    loss+=.115*(s["peak_mae_ms"] or 0)+.018*(s["rise_mae_ms"] or 0)+.020*(s["down_mae_ms"] or 0)
    loss+=1.3*s["toe_yaw_mae_deg"]+2.5*s["heel_pitch_mae_deg"]+.8*s["shoe_spread_mae_deg"]
    loss+=.60*abs(s["spread_range_deg"]-s["ref_spread_range_deg"])+11*(1-s["spread_correlation"])
    if "turn_degrees" in spin:
        loss+=.16*abs(spin["turn_degrees"]-spin["source_turn_degrees"])+.065*spin["turn_tracking_mae_deg"]
    return -loss


def refine(pool,current,field,rng):
    foot,shapes,accents=current
    limits={"detail":([-.05,-.25,-.055,-.22,-.30],[.85,.65,.13,1.20,1.15]),
            "turn_clock":([-.24,-.10,-.11,-.13,-.11,-1.4],[.24,.13,.11,.13,.11,1.4])}
    low,high=map(np.array,limits[field])
    foot=dict(foot)
    foot.setdefault(field,[0.]*len(low))
    parents=archive=[(foot,shapes,accents)]
    def rank_group(group,seeds):
        scores=np.array(pool.map(refine_trial,[(f,s,a,seed) for f,s,a in group for seed in seeds])).reshape(len(group),-1)
        return .60*scores.min(1)+.40*scores.mean(1)
    for g in range(4):
        group=parents.copy()
        for j in range(40):
            center=parents[j%len(parents)][0][field]
            theta=(rng.uniform(low,high) if j%4==0 else
                   np.clip(center+rng.normal(size=len(low))*(high-low)*(.27 if not g else .14),low,high))
            group.append((dict(foot,**{field:theta.tolist()}),shapes,accents))
        top=np.argsort(rank_group(group,(9131+g%2,9235+g%3)))[-5:]
        parents=[group[i] for i in top]
        archive=archive+parents[-3:]
        print(field,g+1,flush=True)
    return archive[np.argmax(rank_group(archive,(9131,9132,9235,9236,9237,9351,9352,9353)))]


def balance_opening(pool,current,prior,reference):
    # 对最密集的连续换脚做扰动复检。每拍在原策略和追拍策略间插值，
    # 优先保留多个初始条件下都能接稳下一步的组合，再按起落时差复选。
    foot,shapes,accents=current
    robot=Imitation(reference)
    ticks=np.array([i for i,_ in robot.events])
    breaks=np.flatnonzero(np.diff(ticks)*DT>1.3)
    count=breaks[0]+1 if len(breaks) else min(4,len(ticks))
    if not count:
        return current
    stop=min(len(robot.time),ticks[count-1]+90)
    old_s,old_a=map(np.array,(prior["event_adjustments"],prior["accents"]))
    rng=np.random.default_rng(83192)
    options=[np.ones(count),np.zeros(count),np.full(count,.5)]
    options.extend(rng.uniform(-.08,1.13,(125,count)))
    group=[]
    for weight in options:
        s,a=shapes.copy(),accents.copy()
        for j,w in enumerate(weight):
            s[j]=old_s[j]+w*(shapes[j]-old_s[j])
            a[j]=old_a[j]+w*(accents[j]-old_a[j])
        group.append((foot,s,a))
    def grade(candidates,seeds):
        scores=np.array(pool.map(step_trial,[(f,s,a,seed,-1,stop) for f,s,a in candidates for seed in seeds])).reshape(len(candidates),-1)
        return .67*scores.min(1)+.33*scores.mean(1)
    top=np.argsort(grade(group,range(16031,16038)))[-14:]
    finalists=[group[i] for i in top]+group[:3]
    return finalists[np.argmax(grade(finalists,range(16361,16401)))]


def angle_trial(job):
    foot,shapes,accents,seed,stop=job
    rows,ok=simulate(foot,shapes,accents,seed,stop)
    if not ok:
        return -300+len(rows)*DT
    s=shoe_metrics(shoe,rows)
    target_count=sum(np.count_nonzero(t<len(rows)-8) for t in shoe.peaks)
    loss=12*(target_count-s["matched"])+.90*(s["peak_mae_ms"] or 0)/10
    loss+=1.4*s["toe_yaw_mae_deg"]+1.3*s["shoe_spread_mae_deg"]+3.5*s["heel_pitch_mae_deg"]
    loss+=.85*abs(s["spread_range_deg"]-s["ref_spread_range_deg"])+12*(1-s["spread_correlation"])
    if stop is None:
        from video_expression import performance_metrics
        spin=performance_metrics(bot,rows)
        loss+=.16*abs(spin.get("turn_degrees",0)-spin.get("source_turn_degrees",0))
    return -loss


def articulate(pool,current,reference):
    foot,shapes,accents=current
    robot=Imitation(reference)
    stop=int((robot.turn[0]-.55)/DT) if robot.turn else len(robot.time)
    rng=np.random.default_rng(387201)
    foot=dict(foot,articulation=[0.]*5)
    lo=np.array([-.15,-.55,-1.8,-.35,-.60])
    hi=np.array([1.30,.75,1.45,.28,.55])
    parents=[(foot,shapes,accents)]
    archive=parents.copy()
    def score(group,seeds,stop):
        s=np.array(pool.map(angle_trial,[(f,sh,a,seed,stop) for f,sh,a in group for seed in seeds])).reshape(len(group),-1)
        return .63*s.min(1)+.37*s.mean(1)
    for g in range(4):
        group=parents.copy()
        for j in range(47):
            center=parents[j%len(parents)][0]["articulation"]
            val=rng.uniform(lo,hi) if j%4==0 else np.clip(center+rng.normal(size=5)*(hi-lo)*.16,lo,hi)
            group.append((dict(foot,articulation=val.tolist()),shapes,accents))
        order=np.argsort(score(group,(24601+g%2,24701+g%3),stop))[-6:]
        parents=[group[i] for i in order]
        archive+=parents
        print("articulation",g+1,flush=True)
    return archive[np.argmax(score(archive,range(26191,26203),None))]


def entry_trial(job):
    from video_expression import performance_metrics
    foot,shapes,accents,seed=job
    rows,ok=simulate(foot,shapes,accents,seed)
    if not ok:
        return -240+len(rows)*DT
    tick,side=min(bot.events,key=lambda e:abs(e[0]*DT-bot.turn[0]))
    curve=rows[:,side+1]
    peaks=find_peaks(curve,height=.002,prominence=.003,distance=7)[0]
    # 转身前一个很浅的摆步容易与另一侧迈步错开。让同侧真实离地达到约 12 mm，
    # 再在高于阈值的候选中优先保留更接近原片峰时刻的动作。
    around=peaks[abs(peaks-tick)<=9]
    merit=max((13*min(curve[k]/.012,1)-1.55*abs(k-tick) for k in around),default=-12.)
    s=shoe_metrics(shoe,rows)
    perf=performance_metrics(bot,rows)
    return (merit+18*s["matched"]-.135*(s["peak_mae_ms"] or 0)-.8*s["unmatched_robot_peaks"]
            -.25*abs(perf["turn_degrees"]-perf["source_turn_degrees"])-.08*perf["turn_tracking_mae_deg"])


def fit_entry(pool,current,reference):
    foot,shapes,accents=current
    robot=Imitation(reference)
    if not robot.turn or not robot.events or min(abs(i*DT-robot.turn[0]) for i,_ in robot.events)>=.65:
        return current
    foot=dict(foot,entry_step=[.06,.14,0.,0.,0.])
    rng=np.random.default_rng(31783)
    lo=np.array([-.11,.08,-.42,-.44,-.25])
    hi=np.array([.22,.27,.95,.44,.25])
    parents=[(foot,shapes,accents)]
    archive=parents.copy()
    def score(group,seeds):
        values=np.array(pool.map(entry_trial,[(f,s,a,seed) for f,s,a in group for seed in seeds])).reshape(len(group),-1)
        return .67*values.min(1)+.33*values.mean(1)
    for g in range(5):
        group=parents.copy()
        for j in range(47):
            center=parents[j%len(parents)][0]["entry_step"]
            v=rng.uniform(lo,hi) if j%4==0 else np.clip(center+rng.normal(size=5)*(hi-lo)*.16,lo,hi)
            group.append((dict(foot,entry_step=v.tolist()),shapes,accents))
        order=np.argsort(score(group,(32601+g%3,32901+g%2)))[-6:]
        parents=[group[i] for i in order]
        archive+=parents[-3:]
        print("entry step",g+1,flush=True)
    return archive[np.argmax(score(archive,range(33681,33693)))]


def write_policy(out,policy,group):
    foot,shapes,accents=group
    policy["performance"]["footwork"]=foot
    policy["event_adjustments"]=np.asarray(shapes).tolist()
    policy["accents"]=np.asarray(accents).tolist()
    temp=out/"policy.pending.json"
    temp.write_text(json.dumps(policy,indent=2))
    temp.replace(out/"policy.json")


def evaluate(reference,model,out):
    import video_expression as expression
    policy=json.loads((out/"policy.json").read_text())
    initialize(reference,model,policy)
    f=policy["performance"]["footwork"]
    for filename,seeds in (("evaluation",range(901,906)),("holdout",range(12001,12006))):
        report={}
        for seed in seeds:
            rows,ok=simulate(f,policy["event_adjustments"],policy["accents"],seed)
            report[seed]={**summarize(bot,rows,ok),**expression.performance_metrics(bot,rows),**shoe_metrics(shoe,rows)}
        (out/(filename+".json")).write_text(json.dumps(report,indent=2))


def train(reference,source,out,stage,workers):
    out.mkdir(exist_ok=True,parents=True)
    policy=json.loads(((out/"policy.json") if (out/"policy.json").exists() else source/"policy.json").read_text())
    model=out/policy["performance"]["model_file"]
    if not model.exists():
        shutil.copyfile(source/model.name,model)
    foot=policy["performance"].get("footwork",dict(motion=[1.,.7,.05,.55,.07,.10,0.,.85],enable=[.12,.02]))
    current=(foot,np.asarray(policy["event_adjustments"]),np.asarray(policy["accents"]))
    with mp.get_context("spawn").Pool(workers,initializer=initialize,initargs=(reference,model,policy)) as pool:
        if stage=="steps":
            best=fit_steps(pool,current,reference,np.random.default_rng(28419))
        elif stage=="balance":
            prior=json.loads((source/"policy.json").read_text())
            best=balance_opening(pool,current,prior,reference)
        elif stage=="articulation":
            best=articulate(pool,current,reference)
        elif stage=="entry":
            best=fit_entry(pool,current,reference)
        elif stage in ("detail","turn_clock"):
            best=refine(pool,current,stage,np.random.default_rng(73641 if stage=="detail" else 97214))
        else:
            best=fit_swivel(pool,current,np.random.default_rng(74833))
    write_policy(out,policy,best)
    evaluate(reference,model,out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("reference","source","output"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--stage",choices=("swivel","steps","detail","balance","articulation","turn_clock","entry"),default="swivel")
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    train(args.reference,args.source,args.output,args.stage,args.workers)
