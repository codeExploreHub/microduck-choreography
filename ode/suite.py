"""Train a phrase-conditioned dance with continuous transitions in the BAM simulation."""
import argparse
import json
import multiprocessing as mp
import copy

import mujoco as mj
import numpy as np
from scipy.signal import find_peaks

import beat_dance
import march
from paths import input_file
from beat_dance import DT, DURATION, PERIOD

OUT = march.OUT.parent / "ode-to-joy-suite"
# 读这段训练代码可以沿着一次候选评估往下看。score_commands 生成动作目标，rollout 在仿真中执行，
# descriptors 从实测轨迹提取幅度，reward 给整个训练窗口打分，train_phrases 再跨随机种子选优。
#
# 轨迹 a 每行是一个 20 ms 控制周期开始时的测量。列号与录制 CSV 的 HEADER 一一对应。
#   0 时间(s)；1 基座高度(m)；2、3 躯干俯仰和侧倾(rad)；4 相对站姿的头部俯仰、5 头部转角(rad)
#   6、7 基座世界坐标 x、y(m)；8、9 左右足底到地面的有符号距离(m)；10、11 左右膝角(rad)
#   12 躯干航向、13 头部侧倾、14 颈角(rad)；15、16 双脚在躯干系的前向位置，17、18 为侧向位置(m)
HEADER = march.HEADER + ",heading_rad,head_roll_rad,neck_rad,left_forward_m,right_forward_m,left_lateral_m,right_lateral_m"
# 参数向量 q 与 NAMES 按位置对应。INITIAL 是起点，SIGMA 决定单次随机扰动的尺度，
# LOW/HIGH 限制训练搜索范围。最初的 32 项分管乐句动作和姿态反馈；谢幕、收势各追加两项。
# 参数保存顺序也用于读取旧策略，例如 q[17] 控制鞠躬，q[34:36] 控制最终的重心反馈。
NAMES = ("opening_depth opening_sweep opening_trim turn head_lead turn_phase entry entry_width "
         "brake low_depth body_wave low_trim kick extension kick_phase restart final_brake bow").split()
INITIAL = np.array([1.0,.95,.02,.26,.55,.4,.12,.40,.26,1.5,.28,.04,.44,.22,.0,.12,.22,.66])
SIGMA = np.array([.33,.26,.075,.12,.22,.47,.23,.16,.27,.37,.14,.09,.19,.13,.32,.23,.26,.18])
LOW = np.array([.45,.45,-.14,.10,.26,-1.,-.40,.12,-.40,.70,.11,-.18,.20,.06,-.90,-.45,-.35,.40])
HIGH = np.array([1.75,1.65,.26,.55,1.20,1.8,.80,1.,1.,2.35,.52,.26,.80,.51,.90,.85,.90,1.05])
NAMES += "plant_bias plant_gain plant_damping plant_velocity walk_bias walk_hip lean kick_bias".split()
INITIAL=np.r_[INITIAL,.055,2.40,.125,.50,.0,.0,0.,0.]
SIGMA=np.r_[SIGMA,.12,.63,.065,.42,.08,.09,.08,.09]
LOW=np.r_[LOW,-.25,.7,-.04,-.5,-.26,-.24,-.24,-.26]
HIGH=np.r_[HIGH,.35,4.5,.31,2.,.26,.25,.24,.26]
NAMES += "step_phase lateral_gain lift_gain restart_width parked_hip bow_ankle".split()
INITIAL=np.r_[INITIAL,0.,1.,1.,.31,0.,0.]
SIGMA=np.r_[SIGMA,.18,.25,.22,.19,.11,.12]
LOW=np.r_[LOW,-.65,.38,.58,.11,-.28,-.29]
HIGH=np.r_[HIGH,.70,1.65,1.38,1.0,.28,.29]


def fade(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)


def window(t,on,off,width=.22):
    # 时间均以秒计。两端乘上平滑的淡入、淡出曲线，避免乐句切换时关节目标突然跳变。
    return fade((t-on)/width)*fade((off-t)/width)


class Suite(march.March):
    def __init__(self):
        super().__init__()
        self.gait=march.weights()
        self.planted=beat_dance.weights()
        self.sites=[self.m.site(n+"_foot").id for n in ("left","right")]
        self.lo,self.hi=self.m.jnt_range[1:].T
        self.rest_friction=self.m.dof_frictionloss.copy()
        self.rest_damping=self.m.dof_damping.copy()

    def reset(self,seed):
        self.m.dof_frictionloss[:]=self.rest_friction
        self.m.dof_damping[:]=self.rest_damping
        self.bam.last_ts=0.
        super().reset(seed)

    def score_commands(self,q,t):
        # q 是本轮候选编舞，p 是已训练的基础步态，t 是从曲首计起的秒数数组。
        # PERIOD=0.5 秒。整数拍的奇偶决定摆动腿，小数部分决定这只脚在一拍中的摆动进度。
        # 输出 cmds 的形状为 [控制周期数, 14 个关节]，单位 rad；其余数组供实时反馈选腿和混合姿势。
        p=self.gait
        b=(t-p[-2])/PERIOD+q[26]*fade(t-22)
        swing_phase=b+p[1]
        left=np.floor(swing_phase).astype(int)%2==0
        x=(swing_phase%1-.5)/p[2]
        pulse=np.where(np.abs(x)<.5,np.cos(np.pi*x)**2,0.)
        groove=np.pi*b
        kicks=window(t,24.10,29.80,.60)
        # pre 混合双脚支撑姿态 pose 与踏步姿态 walk；moving 单独控制踏步幅度。
        # 因此可以先换到合适的站姿，再抬脚。左右腿使用相反的关节轴符号执行镜像动作。
        moving=window(t,23.8-q[15],30.-q[16],q[29])
        pre=fade((t-22.7)/.90)*(1-q[32]*fade((t-29.92)/.72)) if len(q)>32 else fade((t-22.7)/.90)
        walk=np.broadcast_to(self.home,(len(t),14)).copy()
        for hip,active,sign in [(2,left,1),(11,~left,-1)]:
            swing=pulse*active*moving
            bend=p[5]+swing*p[0]*q[28]
            walk[:,hip:hip+3]+=bend[:,None]*self.squat[hip:hip+3]
            kick=swing*(p[6]+q[12]*kicks)
            walk[:,hip]+=sign*(p[7]+q[23]*moving-kick)
            walk[:,hip+2]+=sign*kick
            # 摆动后半程联动膝与踝，形成落脚前的甩腿；只有当前摆动侧收到这项指令。
            flick=kicks*active*np.maximum(0,np.sin(2*np.pi*(swing_phase%1)-1.8+q[14]))**2
            walk[:,hip+1]-=sign*q[13]*flick
            walk[:,hip+2]-=sign*q[13]*flick*.5
            walk[:,hip-1]+=moving*q[27]*p[3]*np.sin(groove+p[4])-sign*p[13]
        walk[:,5]+=.12*kicks*np.sin(groove)
        walk[:,6]+=.22*np.cos(2*groove+1.35)*moving
        walk[:,7]+=.26*np.cos(groove+.5)*moving
        walk[:,8]+=.17*kicks*np.sin(groove+.5)

        # 开场用较慢的 greeting 屈膝配合扫视。第三句把 double 的快弹和 bass 的慢重音叠加；
        # freeze 窗口压低弹动、保留偏头姿势。末尾的 bow 同时驱动腿、颈、头，形成俯身和回正。
        opening=window(t,-.75,7.4,.55)
        low=window(t,16.25,23.45,.50)
        freeze=window(t,20.90,21.76,.16)
        bow=window(t,30.25,31.86,.65)
        walk+=q[17]*bow[:,None]*self.squat
        park=fade((t-29.85)/.52)
        walk[:,2]+=q[30]*bow+(q[33]*park if len(q)>33 else 0.)
        walk[:,11]-=q[30]*bow+(q[33]*park if len(q)>33 else 0.)
        walk[:,5]+=(.17-.48*bow)*fade((t-30)/.5)
        walk[:,6]+=q[17]*bow
        arc=np.sin(np.pi*t/2)
        greeting=(.5-.5*np.cos(np.pi*t))**1.45
        double=(.5+.5*np.cos(2*groove+.3*np.sin(groove)))**2
        bass=(.5+.5*np.cos(groove+.3))**1.3
        crouch=(opening*(.08+q[0]*greeting)+low*(.22+q[9]*(.56*double+.44*bass))*
                (1-freeze)+q[17]*bow)
        pose=np.broadcast_to(self.home,(len(t),14)).copy()+crouch[:,None]*self.squat
        trim=self.planted[7]+q[2]*opening+q[11]*low+q[30]*bow
        pose[:,2]+=trim
        pose[:,11]-=trim
        lateral=q[10]*low*np.sin(groove/2)*(1-freeze)
        pose[:,2:5]+=lateral[:,None]*self.squat[2:5]
        pose[:,11:14]-=lateral[:,None]*self.squat[11:14]
        pose[:,5]+=-.18*opening*greeting-.20*low*double*(1-freeze)-.26*bow
        pose[:,6]+=.30*opening*greeting+low*(.38*double-.18*bass)*(1-freeze)+q[17]*bow
        pose[:,7]+=q[1]*opening*np.tanh(1.7*arc)+low*(.72*np.sin(groove/2)*(1-freeze)-.58*freeze)
        pose[:,8]+=.32*opening*np.cos(np.pi*t/2)+low*(.40*np.cos(groove/2)*(1-freeze)+.34*freeze)
        # 第二句让双髋同向转、头反向回望，并交替松膝。机身实际能转多少由双脚接触和摩擦决定。
        swivel=window(t,7.65,16.18,.52)
        winding=np.sin(groove/2+q[5])
        pose[:,0]+=swivel*q[3]*winding
        pose[:,9]+=swivel*q[3]*winding
        pose[:,7]-=swivel*q[4]*winding
        pose[:,8]+=swivel*.24*np.cos(groove/2+q[5])
        for hip,sign in [(2,1),(11,-1)]:
            bend=swivel*((.55+q[6])+(.38+q[7])*np.maximum(0.,sign*np.sin(groove))**2)
            pose[:,hip:hip+3]+=bend[:,None]*self.squat[hip:hip+3]
            pose[:,hip-1]+=swivel*(.13*np.sin(groove+.35)+sign*.05*winding)
        cmds=pose*(1-pre[:,None])+walk*pre[:,None]
        return cmds,pre,moving,left,.5-.5*np.cos(2*np.pi*(swing_phase%1))

    def rollout(self,q,seed,start,seconds,capture=None,restore=None):
        # start 是乐谱中的绝对时间，seconds 是本次要评的时长。返回 (窗口得分, 实测轨迹, 是否完成)。
        # 从曲首开始会先热身 60 个控制周期（1.2 秒），热身不写入轨迹。从前一乐句快照续跑则直接计分。
        if restore is None:
            self.reset(seed)
        else:
            state,ts,torque,vin,friction,damping=restore
            mj.mj_copyData(self.d,self.m,state)
            self.bam.last_ts=ts
            self.bam._prev_motor_torque=torque.copy()
            self.bam.model.actuator.vin=vin
            self.m.dof_frictionloss[:]=friction
            self.m.dof_damping[:]=damping
        p=self.gait
        ticks=round(seconds/DT)
        warm=60 if restore is None else 0
        t=start+np.arange(-warm,ticks)*DT
        cmds,pre,moving,left,swing=self.score_commands(q,t)
        d=self.d
        rows=[]
        complete=True
        for k,cmd in enumerate(cmds):
            r=d.xmat[self.trunk]
            pitch=np.arcsin(np.clip(-r[6],-1,1))
            roll=np.arctan2(r[7],r[8])
            fwd=r[0]*d.qvel[0]+r[3]*d.qvel[1]
            # 踏步时用基础步态的俯仰/角速度反馈修正脚踝；双脚支撑时还考虑水平速度。
            # 按 pre 混合两套校正，再以相反的关节轴符号施加到左右踝。
            ankle=np.clip(p[8]+q[25]*moving[k]+(q[31] if t[k]>=30 else 0)+p[9]*(pitch-p[16])+p[10]*d.qvel[4],-.61,.61)
            planted=np.clip(q[18]+(q[31] if t[k]>=30 else 0)+q[19]*(pitch-q[24])+q[20]*d.qvel[4]+q[21]*fwd,-.65,.65)
            correction=pre[k]*ankle+(1-pre[k])*planted
            if len(q)>34 and t[k]>=29.9:
                # 谢幕时把“质心减去双脚中心”的水平位移投影到躯干前向（m）。
                # q[34]、q[35] 将位移换成踝、髋角度校正；每项限幅 0.38 rad，并在半秒内渐入。
                engagement=min(1.,(t[k]-29.9)/.5)
                feet_center=(d.site_xpos[self.sites[0],:2]+d.site_xpos[self.sites[1],:2])*.5
                offset=d.subtree_com[self.trunk,:2]-feet_center
                fore=offset[0]*r[0]+offset[1]*r[3]
                correction+=engagement*np.clip(q[34]*fore,-.38,.38)
                hip_fix=engagement*np.clip(q[35]*fore,-.38,.38)
                cmd[2]+=hip_fix
                cmd[11]-=hip_fix
            cmd[4]+=correction
            cmd[13]-=correction
            lr=pre[k]*np.clip(p[11]*roll+p[12]*d.qvel[3],-.32,.32)
            cmd[1]+=lr
            cmd[10]+=lr
            lat=-r[3]*d.qvel[0]+r[0]*d.qvel[1]
            scale=moving[k]*swing[k]
            hip=2 if left[k] else 11
            # 沿前向和侧向速度调整摆动脚的落点。相位权重 scale 使修正在摆动中段较强。
            delta=(-1 if left[k] else 1)*scale*np.clip(p[14]*fwd+p[15]*(pitch-p[16]),-.64,.64)
            cmd[hip]+=delta
            cmd[hip+2]-=delta
            cmd[hip-1]+=scale*np.clip(p[20]*lat,-.28,.28)
            if k>=warm:
                if capture and (k-warm)%2==0:
                    capture(self,k-warm)
                rel=(d.site_xpos[self.sites]-d.qpos[:3]) @ r.reshape(3,3)
                rows.append([t[k],d.qpos[2],pitch,roll,d.qpos[13]-self.home[6],d.qpos[14],
                             *d.qpos[:2],self.sole_height(0),self.sole_height(1),d.qpos[10],d.qpos[19],
                             np.arctan2(r[3],r[0]),d.qpos[15],d.qpos[12],*rel[:,0],*rel[:,1]])
            self.step(np.clip(cmd,self.lo,self.hi))
            # 每条指令经 BAM 推进 4 个 5 ms 物理步。步后检查躯干竖轴与世界竖轴的点积、
            # 基座高度(m)和状态有限性。任一条件触发就结束这一回合，已记录的轨迹仍参与评分。
            if d.xmat[self.trunk,8]<.64 or d.qpos[2]<.059 or not np.isfinite(d.qpos).all():
                complete=False
                break
        data=np.array(rows).reshape(-1,19)
        return reward(data,seconds,complete),data,complete


def region(a,on,off):
    return a[(a[:,0]>=on)&(a[:,0]<off)]


def span(a,col):
    # 用第 95 与第 5 百分位数之差表示典型活动范围，减少单次碰撞尖峰的影响。少于 5 帧时返回 0。
    return float(np.ptp(np.percentile(a[:,col],[5,95]))) if len(a)>4 else 0.


def descriptors(a):
    # 按乐谱的绝对时间截取各动作的测量窗口，区间左闭右开。某个短段没有覆盖的动作得 0。
    # 开场/双弹用基座高度变化量衡量屈膝；转身先展开跨越 ±π 的航向，再取最大值减最小值。
    # 摆腿距离取两脚相对躯干的前向活动范围之均值，抬脚项取两脚足底距离活动范围中较大的一项。
    # 鞠躬使用相对站姿头部俯仰角的第 95 百分位。下列指标在此统一换算成度和毫米。
    intro=region(a,.2,7)
    spin=region(a,8.2,15.7)
    low=region(a,16.5,23.4)
    kicks=region(a,24.25,29.8)
    still=region(a,21.22,21.68)
    bow=region(a,30.65,31.65)
    return dict(
        opening_head_sweep_deg=np.degrees(span(intro,5)),opening_bend_mm=1000*span(intro,1),
        turning_heading_range_deg=np.degrees(np.ptp(np.unwrap(spin[:,12]))) if len(spin)>4 else 0.,
        turn_foot_lift_mm=1000*max(span(spin,8),span(spin,9)),
        low_bounce_mm=1000*span(low,1),low_head_tilt_deg=np.degrees(span(low,13)),
        pause_knee_range_deg=np.degrees(max(span(still,10),span(still,11))),
        kick_stride_mm=1000*(span(kicks,15)+span(kicks,16))/2,
        kick_lift_mm=1000*max(span(kicks,8),span(kicks,9)),
        bow_head_pitch_deg=np.degrees(np.percentile(bow[:,4],95)) if len(bow)>4 else 0.)


def reward(a,length,complete):
    # 单次仿真窗口的标量奖励，分数越高越好。a 是实测轨迹，length 是要求完成的秒数。
    # 总分 = 60 × 已记录时长 / 要求时长 + 5 × 完成标志 + 九项动作分之和 − 0.04 × 定格膝角范围(度)。
    # 例如要求 8 秒、记录 6 秒后失稳，时长项得 45 分，完成项得 0 分；已有动作仍按实测值计分。
    # 若连一帧正片都没记录到（例如热身时已倒下），直接返回 -150。
    if not len(a):
        return -150.
    v=descriptors(a)
    # goals 的数字是各项获得 1 分的参考幅度。调大某个目标后，需要更大的动作幅度才能拿满该项的 1.25 分。
    # 开场看扫视角和屈膝高度变化，扭身看航向和足底高度变化，双弹看身体起伏和头部侧倾，
    # 收尾看脚的前后摆幅、离地幅度及鞠躬角。某一项偏小只会少得该项的分，仍可完成全曲。
    goals=[("opening_head_sweep_deg",86),("opening_bend_mm",18),
           ("turning_heading_range_deg",70),("turn_foot_lift_mm",28),
           ("low_bounce_mm",21),("low_head_tilt_deg",32),
           ("kick_stride_mm",42),("kick_lift_mm",30),("bow_head_pitch_deg",32)]
    merit=sum(min(1.25,max(0.,v[key]/goal)) for key,goal in goals)
    # 每项 = clip(实测值 / 目标值, 0, 1.25)。例如扫视 43° 对应目标 86°，得 0.5 分；
    # 达到 107.5° 即得该项上限 1.25 分。九项合计最多 11.25 分，单项夸张动作的收益有限。
    # 定格取 21.22–21.68 秒内左右膝典型活动范围中较大者；晃动 10° 扣 0.4 分。
    return 60*len(a)*DT/length+5*complete+merit-.04*v["pause_knee_range_deg"]


def metrics(a,complete):
    # 评估报告另行统计动作出现的次数。例如在负高度上找峰可数出下蹲，在足底距离上找峰可数出抬脚。
    # 这些次数便于对照视频；训练奖励使用上面 descriptors 中的幅度。
    result={k:round(float(v),1) for k,v in descriptors(a).items()}
    swivels=region(a,8.25,15.75)
    if len(swivels)>10:
        yaw=np.unwrap(swivels[:,12])
        peaks=find_peaks(yaw,prominence=np.radians(8),distance=18)[0]
        valleys=find_peaks(-yaw,prominence=np.radians(8),distance=18)[0]
        result["swivel_reversals"]=len(peaks)+len(valleys)
        result["swivel_head_sweep_deg"]=round(float(np.degrees(span(swivels,5))),1)
    dip=region(a,16.6,20.9)
    result["dip_accents_before_hold"]=len(find_peaks(-dip[:,1],prominence=.003,distance=12)[0])
    pause=region(a,21.22,21.68)
    if len(pause):
        result["hold_base_height_span_mm"]=round(float(np.ptp(pause[:,1])*1000),1)
    end=region(a,31.4,32.)
    if len(end):
        result["closing_double_support_fraction"]=float(np.mean(np.max(end[:,8:10],axis=1)<=0))
    for key,on,off in [("turn",8,16),("kick",24,30)]:
        block=region(a,on,off)
        for side,col in [("left",8),("right",9)]:
            peaks=find_peaks(block[:,col],height=.010,prominence=.008,distance=10)[0]
            result[f"{key}_{side}_lifts"]=len(peaks)
    result.update(completed=bool(complete),seconds=round(len(a)*DT,2))
    return result


def init_worker():
    global bot, checkpoints
    bot=Suite()
    checkpoints={}


def trial(task):
    q,seed,length=task
    score,a,ok=bot.rollout(q,seed,0,length)
    return score


def weights():
    return np.array(json.loads(input_file(OUT,"policy.json").read_text())["weights"])


def practice(task):
    # 用上一阶段赢出的 prior 跑到 start，缓存 MuJoCo 数据、BAM 时间/力矩/电压及可变的摩擦阻尼。
    # 同一起点、种子、前缀策略下的所有候选都从同一物理状态续跑，才能公平比较换步效果。
    q,prior,seed,start,end=task
    state=None
    if start:
        key=(start,seed,prior.tobytes())
        if key not in checkpoints:
            if len(checkpoints)>30:
                checkpoints.clear()
            _,_,ok=bot.rollout(prior,seed,0,start)
            if not ok:
                checkpoints[key]=None
            else:
                checkpoints[key]=(copy.copy(bot.d),bot.bam.last_ts,bot.bam._prev_motor_torque.copy(),
                                  bot.bam.model.actuator.vin,bot.m.dof_frictionloss.copy(),bot.m.dof_damping.copy())
        state=checkpoints[key]
        if state is None:
            # 前缀策略在到达窗口前已经失稳。-120 是这个起点不可用的标记，区别于窗口内的提前终止。
            return -120.
    val,a,ok=bot.rollout(q,seed,start,end-start,restore=state)
    if start>=28.9 and ok:
        # 最终平衡搜索从 29 秒起步。完成窗口后，额外考察曲终到 end 的站姿：
        # 躯干俯仰与侧倾的平均绝对角度(rad)乘 2.5，基座高度极差(m)乘 12，两项都从得分扣除。
        settled=region(a,32.,end)
        if len(settled):
            val-=2.5*np.mean(np.abs(settled[:,2:4]))+np.ptp(settled[:,1])*12
    return val


def train_phrases():
    OUT.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(1069)
    source=input_file(OUT,"opening-seed.json")
    current=INITIAL.copy()
    if source.exists():
        seed=json.loads(source.read_text())
        current[:len(seed)]=seed
        current[3:5]=[.39,.82]
        current[23]=0.
        current[25]=0.
    history=[]
    groups=[(0.,7.45,[0,1,2,18,19,20,21,24],5),(7.,16.35,[3,4,5,6,7],8),
            (16.3,22.45,[9,10,11],7),(22.,29.35,[12,13,14,15,23,25,26,27,28,29],29),
            (28.,32.,[16,17,30,31],16)]
    with mp.get_context("spawn").Pool(8,initializer=init_worker) as pool:
        for stage,(start,end,idx,ngen) in enumerate(groups):
            # 每组给出起止秒数、可变参数下标、轮数。五个略有重叠的窗口覆盖四乐句和谢幕；
            # 每代保留父代，补足 29 个候选，仅扰动 idx，借助固定的其余参数延续已学会的动作。
            parents=[current.copy()]
            archive=[]
            for gen in range(ngen):
                pop=list(parents)
                for i in range(29-len(parents)):
                    q=parents[i%len(parents)].copy()
                    q[idx]+=rng.normal(size=len(idx))*SIGMA[idx]*(1.1 if i%4==0 else .36)
                    pop.append(np.clip(q,LOW,HIGH))
                seeds=(1121,1313,1582) if gen%2==0 else (1324,1449)
                scores=np.array(pool.map(practice,[(q,current,s,start,end) for q in pop for s in seeds])).reshape(-1,len(seeds))
                rank=.60*scores.min(1)+.40*scores.mean(1)
                # 同一候选用多个初始姿态与电压试跑，最差分占 60%、平均分占 40%。
                # 取前 4 名作下一代父代。每段结束后，各代优胜者和末代父代再用 7 个种子复选。
                order=np.argsort(rank)[::-1]
                parents=[pop[i] for i in order[:4]]
                archive.append(parents[0])
                entry=[stage,gen,round(float(rank.max()),2)]
                history.append(entry)
                print(entry,flush=True)
            candidates=archive+parents
            seeds=(1121,1313,1582,1324,1449,1910,1920)
            scores=np.array(pool.map(practice,[(q,current,s,start,end) for q in candidates for s in seeds])).reshape(-1,len(seeds))
            rank=.50*scores.min(1)+.50*scores.mean(1)
            current=candidates[rank.argmax()]
            print("Selected",stage,scores[rank.argmax()].round(2),flush=True)
            saved=dict(parameters=dict(zip(NAMES,current)),weights=current.tolist(),training=history,
                       stage=stage,method="population policy search with continuous simulated handoffs")
            (OUT/"phrases-state.json").write_text(json.dumps(saved,indent=2))
    (OUT/"policy.json").write_text(json.dumps(saved,indent=2))


def train_cadence():
    # 从 32 项乐句参数出发，追加站姿混合比例与髋部微调，专练 28–33.5 秒的摆腿、鞠躬和抬头。
    # 音乐长 32 秒，多出的 1.5 秒也必须站稳才能拿到完成分。每代 41 个候选，留 5 个父代。
    saved=json.loads(input_file(OUT,"policy.json").read_text())
    prior=np.r_[saved["weights"][:32],.65,0.]
    rng=np.random.default_rng(8327)
    parents=[prior]
    archive=[]
    idx=[16,17,30,31,32,33]
    lo=[-.40,.30,-.80,-.44,0.,-.60]
    hi=[.85,1.05,.65,.48,1.,.58]
    spread=[.25,.18,.25,.18,.28,.25]
    history=[]
    with mp.get_context("spawn").Pool(8,initializer=init_worker) as pool:
        for g in range(25):
            pop=list(parents)
            for i in range(41-len(parents)):
                q=parents[i%len(parents)].copy()
                q[idx]=np.clip(q[idx]+rng.normal(size=len(idx))*spread*(1.3 if i%3==0 else .50),lo,hi)
                pop.append(q)
            seeds=(1121,1313,1582) if g%2==0 else (1324,1449)
            scores=np.array(pool.map(practice,[(q,prior,s,28.,33.5) for q in pop for s in seeds])).reshape(-1,len(seeds))
            rank=.58*scores.min(1)+.42*scores.mean(1)
            order=np.argsort(rank)[::-1]
            parents=[pop[i] for i in order[:5]]
            archive.append(parents[0])
            history.append(round(float(rank.max()),2))
            print(g,history[-1],flush=True)
        seeds=(1121,1313,1582,1324,1449,1910,1920,7021,7022)
        scores=np.array(pool.map(practice,[(q,prior,s,28.,33.5) for q in archive for s in seeds])).reshape(-1,len(seeds))
        q=archive[(.5*scores.min(1)+.5*scores.mean(1)).argmax()]
    saved.update(parameters=dict(zip(NAMES+["park_mix","park_hip"],q)),weights=q.tolist(),cadence_training=history)
    (OUT/"policy.json").write_text(json.dumps(saved,indent=2))


def balance_finish():
    # 追加两项“质心相对双脚位置 → 踝/髋修正”的增益，在 29–33.5 秒一起微调收势参数。
    # 训练排名兼顾最差种子与平均表现，最后用更多种子复选，保存这套 36 项策略参数。
    saved=json.loads(input_file(OUT,"policy.json").read_text())
    prior=np.r_[saved["weights"][:34],0.,0.]
    idx=[17,30,31,32,33,34,35]
    lo=[.35,-.8,-.48,0.,-.66,-23.,-23.]
    hi=[.98,.7,.48,1.,.66,23.,23.]
    spread=np.array([.13,.13,.105,.18,.14,6.,6.])
    parents=[prior]
    rng=np.random.default_rng(71933)
    history=[]
    archive=[prior]
    with mp.get_context("spawn").Pool(8,initializer=init_worker) as pool:
        def ranks(pop,seeds):
            scores=np.array(pool.map(practice,[(q,prior,s,29.,33.5) for q in pop for s in seeds])).reshape(-1,len(seeds))
            # 只有一整列候选都没有超过 -120 时才排除该种子，免得无法抵达起点的前缀决定谢幕排名。
            scores=scores[:,np.any(scores>-120,axis=0)]
            return np.min(scores,axis=1)*.55+np.mean(scores,axis=1)*.45
        for g in range(14):
            pop=list(parents)
            for i in range(32-len(parents)):
                q=parents[i%len(parents)].copy()
                q[idx]=np.clip(q[idx]+rng.normal(size=len(idx))*spread*(.45 if i%3 else 1.15),lo,hi)
                pop.append(q)
            seeds=(6191,6192,6193,6194,1582) if g%2 else (6195,6196,6197,6198,1121)
            rank=ranks(pop,seeds)
            order=np.argsort(rank)[::-1]
            parents=[pop[i] for i in order[:4]]
            history.append(round(float(rank.max()),2))
            archive.append(parents[0])
            print(g,history[-1],flush=True)
        rank=ranks(archive,(6191,6192,6193,6194,6195,6196,6197,6198,7003,7004,7005,7006,1121,1582))
    q=archive[rank.argmax()]
    saved.update(parameters=dict(zip(NAMES+["park_mix","park_hip","support_ankle","support_hip"],q)),
                 weights=q.tolist(),support_balance_training=history)
    (OUT/"policy.json").write_text(json.dumps(saved,indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["train","phrases","cadence","balance","evaluate","probe"])
    args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.action=="balance":
        balance_finish()
    elif args.action=="cadence":
        train_cadence()
    elif args.action in ("train","phrases"):
        train_phrases()
    else:
        duck=Suite()
        out={}
        for seed in (range(901,909) if args.action=="evaluate" else [901]):
            duration=DURATION+1.5 if args.action=="evaluate" else DURATION
            # 正式评估比音乐多跑 1.5 秒。动作指标只取前 32 秒，最后另存一个布尔值报告曲终后是否仍站稳。
            _,a,ok=duck.rollout(weights() if args.action=="evaluate" else INITIAL,seed,0,duration)
            out[seed]=metrics(a[:round(DURATION/DT)],ok or len(a)>round(DURATION/DT))
            if args.action=="evaluate":
                out[seed]["stood_through_1_5s_after_music"]=bool(ok)
            print(seed,out[seed],flush=True)
        if args.action=="evaluate":
            (OUT/"evaluation.json").write_text(json.dumps(out,indent=2))
