"""Learn beat-timed alternating steps using signed sole clearance in free-base MuJoCo."""
import argparse
import json
import multiprocessing as mp

import mujoco as mj
import numpy as np

from beat_dance import Duck, DT, DURATION, OUT as FIRST_RUN, PERIOD
from paths import input_file

OUT = FIRST_RUN.parent / "ode-to-joy-march"
LABELS = ("lift knee_phase pulse_width weight_shift shift_phase stance_bend kick "
          "hip_trim ankle_trim pitch_gain pitch_damping roll_gain roll_damping stance_width "
          "placement_velocity placement_pitch pitch_target "
          "swing_lead_in ramp_time sway_lead_in lateral_placement").split()
INITIAL = np.array([1.55,.12,.78,.16,1.1,.18,.12,.10,.035,1.0,.025,.28,.024,.055])
SPREAD = np.array([.32,.12,.15,.18,.65,.20,.18,.095,.08,.35,.028,.45,.04,.08])
LOW = np.array([.75,-.12,.32,-.45,-2.5,-.16,-.42,-.25,-.24,-.3,-.09,-1.9,-.14,-.16])
HIGH = np.array([2.18,.40,1.00,.45,3.2,.74,.60,.32,.30,2.5,.20,1.9,.14,.24])
INITIAL=np.r_[INITIAL,1.8,.50,-.12]
SPREAD=np.r_[SPREAD,1.25,.65,.09]
LOW=np.r_[LOW,-2.0,-1.2,-.35]
HIGH=np.r_[HIGH,6.,3.,.2]
INITIAL=np.r_[INITIAL,.04,.30,0.,0.]
SPREAD=np.r_[SPREAD,.28,.34,.23,.70]
LOW=np.r_[LOW,-.12,.12,-.35,-2.]
HIGH=np.r_[HIGH,.80,1.10,.65,2.]
HEADER = ("seconds,base_height_m,trunk_pitch_rad,trunk_roll_rad,head_pitch_relative_rad,"
          "head_yaw_rad,base_x_m,base_y_m,left_sole_m,right_sole_m,left_knee_rad,right_knee_rad")


class March(Duck):
    def __init__(self):
        super().__init__()
        self.floor = self.m.geom("floor").id
        self.feet = [self.m.geom(n+"_foot_collision").id for n in ("left","right")]

    def sole_height(self, side):
        # 用脚底碰撞几何体到地面的有符号最短距离（m）。正数表示离地，等于或小于零按接触处理。
        # 直接量脚底可以区分真正的抬脚和双膝弯曲但脚仍贴地的动作。
        return mj.mj_geomDistance(self.m,self.d,self.floor,self.feet[side],.3,None)

    def rollout(self,p,seed,start,seconds,capture=None):
        self.reset(seed)
        ticks = round(seconds/DT)
        delay, lead_in = p[len(LABELS):] if len(p)>len(LABELS) else (0.,0.)
        warmup = 50+round(lead_in/DT)
        times = np.arange(-warmup,ticks)*DT
        beat = (times+start-delay)/PERIOD
        # 每拍由一条腿做一次余弦平方摆动。整数拍的奇偶切换左右腿，p[1] 调相位，p[2] 调摆动宽度。
        # ramp 逐渐增加抬腿幅度，shift_ramp 单独控制侧移开始时刻，让重心有机会先移向支撑腿。
        ramp = np.clip((times+lead_in-delay+p[17])/p[18],0,1)
        swing_beat = beat+p[1]
        x = ((swing_beat%1)-.50)/p[2]
        pulse = np.where(np.abs(x)<.5,np.cos(np.pi*x)**2,0)*ramp
        left = np.floor(swing_beat).astype(int)%2 == 0
        accent = np.select([beat<16,beat<32,beat<48],[.93,1.04,.89],default=1.05)
        shift_ramp = np.clip((times+lead_in-delay+p[17]+p[19])/p[18],0,1)
        shift = p[3]*np.sin(np.pi*beat+p[4])*shift_ramp
        nod = np.cos(2*np.pi*beat+1.35)*ramp
        targets = np.broadcast_to(self.home,(len(times),14)).copy()
        for side,base,active,sign in [(0,2,left,1),(1,11,~left,-1)]:
            swing = pulse*active
            bend = p[5]*ramp + swing*p[0]*accent
            targets[:,base:base+3] += bend[:,None]*self.squat[base:base+3]
            targets[:,base] += sign*(p[7]-p[6]*swing)
            targets[:,base+2] += sign*p[6]*swing
            targets[:,base-1] += shift-sign*p[13]*ramp
        targets[:,5] -= .04*nod
        targets[:,6] += .24*nod
        targets[:,7] += .26*np.cos(np.pi*beat+.5)*ramp
        rows = []
        data = self.d
        upright = True
        for k,cmd in enumerate(targets):
            r = data.xmat[self.trunk]
            pitch = np.arcsin(np.clip(-r[6],-1,1))
            roll = np.arctan2(r[7],r[8])
            # 俯仰角与角速度通过脚踝调前后平衡，侧倾角与角速度通过髋部调左右平衡。
            # 左右踝的关节轴相反，所以同一前后修正量在两个踝上分别加、减。
            ap = np.clip(p[8]+p[9]*(pitch-p[16])+p[10]*data.qvel[4],-.57,.57)
            lr = np.clip(p[11]*roll+p[12]*data.qvel[3],-.32,.32)
            cmd[4] += ap
            cmd[13] -= ap
            cmd[1] += lr
            cmd[10] += lr
            # Shift the swing foot in the direction of a developing fall.
            forward_speed = r[0]*data.qvel[0]+r[3]*data.qvel[1]
            foot_x = np.clip(p[14]*forward_speed+p[15]*(pitch-p[16]),-.64,.64)*ramp[k]
            # Gradual release after touchdown avoids dragging the supporting sole.
            swing_mix=.5-.5*np.cos(2*np.pi*(swing_beat[k]%1))
            hip = 2 if left[k] else 11
            delta = (-1 if left[k] else 1)*foot_x*swing_mix
            cmd[hip] += delta
            cmd[hip+2] -= delta
            lateral_speed = -r[3]*data.qvel[0]+r[0]*data.qvel[1]
            cmd[hip-1] += np.clip(p[20]*lateral_speed,-.28,.28)*swing_mix*ramp[k]
            cmd[:] = np.clip(cmd,self.m.jnt_range[1:,0],self.m.jnt_range[1:,1])
            if k >= warmup:
                if capture and (k-warmup)%2 == 0:
                    capture(self,k-warmup)
                rows.append([times[k]+start,data.qpos[2],pitch,roll,data.qpos[13]-self.home[6],
                             data.qpos[14],*data.qpos[:2],self.sole_height(0),self.sole_height(1),
                             data.qpos[10],data.qpos[19]])
            self.step(cmd)
            if data.xmat[self.trunk,8]<.65 or data.qpos[2]<.062 or not np.isfinite(data.qpos).all():
                upright=False
                break
        a = np.asarray(rows).reshape(-1,12)
        if len(a)<1:
            return -130.,a,False
        # 120 BPM、50 Hz 下每拍有 25 帧。先取完整的拍，再按乐谱指定哪一侧应抬脚。
        # 末尾不足一拍的样本仍计入下方姿态和提前终止扣分，但不参与完整拍的抬脚评分。
        n = len(a)//25
        if n:
            blocks = a[:n*25,8:10].reshape(n,25,2)
            sides = (np.rint(start/PERIOD).astype(int)+np.arange(n))%2
            swing = blocks[np.arange(n),:,sides]
            support = blocks[np.arange(n),:,1-sides]
            peak = np.max(swing,axis=1)
            # height 取每拍摆动脚的最高离地距离，用 25 mm 归一化，单拍封顶为 1，最后跨拍求均值。
            # shape 比较全部拍内样本与正弦平方曲线：在拍中抬高、在拍的两端贴地。
            # 单帧绝对误差除以 25 mm 后最多计 2。只瞬间抬脚虽能拿到高度分，整拍形状仍会被扣分。
            # stance 只罚支撑脚超过 2 mm 容差的部分，除以 25 mm。两脚一起跳起会在这里损失分数。
            height = np.minimum(1,peak/.025).mean()
            goal = np.sin(np.pi*(np.arange(25)+.5)/25)**2
            shape = np.mean(np.minimum(np.abs(swing/.025-goal[None,:]),2))
            stance = np.mean(np.maximum(0,support-.002))/.025
            reward = 12*height-2.5*shape-4*stance
        else:
            # 正片有数据但不足一拍时从 -8 分起算。连一帧都没录到时上方直接返回 -130。
            reward=-8
        drift = np.linalg.norm(a[-1,6:8])
        # 从步态得分再扣三项。躯干俯仰/侧倾取弧度平方的均值；水平漂移取末帧基座到原点的距离(m)，
        # 允许距离随窗口时长增加，漂移最多扣 4 分。提前失稳额外扣 3 + 18 × 未完成比例。
        reward -= 1.5*np.mean(a[:,2:4]**2)/.05 + min(4,drift/(.015+seconds*.006))
        reward -= (0 if upright else 3+18*(1-len(a)/ticks))
        return float(reward),a,upright


def metrics(a,complete):
    # 评价从第 0 拍开始的轨迹。合格的一步要在同一拍看到摆动脚至少离地 10 mm、此时支撑脚触地，
    # 并在峰值之后重新触地。查找落脚可延伸到下一拍开头的 8 帧（160 ms）。
    # 每一步以拍末为目标落脚时刻。负误差表示提前，正误差表示滞后，汇总时取绝对值。
    events = []
    for b in range(len(a)//25):
        side = b%2
        swing = a[b*25:(b+1)*25,8+side]
        j = int(np.argmax(swing))+b*25
        end = min(len(a),(b+1)*25+8)
        touch = np.flatnonzero(a[j+1:end,8+side]<=0.)
        grounded = len(touch)>0
        is_step = bool(a[j,8+side]>=.010 and a[j,9-side]<=0. and grounded)
        landing = float(a[j+1+touch[0],0]) if grounded else None
        events.append(dict(beat=b+1,foot=("left","right")[side],step=is_step,
                           peak_mm=round(float(a[j,8+side]*1000),1),landing_s=landing,
                           landing_error_ms=round(1000*(landing-(b+1)*PERIOD)) if grounded else None))
    steps = [e for e in events if e["step"]]
    result = dict(completed=bool(complete),seconds=len(a)*DT,qualified_steps=len(steps))
    for knee,side in enumerate(("left","right")):
        selected=[e["peak_mm"] for e in steps if e["foot"]==side]
        result[side+"_steps"]=len(selected)
        result[side+"_median_lift_mm"]=round(float(np.median(selected)),1) if selected else None
        spans = [np.degrees(np.ptp(a[b*25:(b+1)*25,10+knee]))
                 for b,e in enumerate(events) if e["foot"]==side and e["step"]]
        result[side+"_median_knee_travel_deg"]=round(float(np.median(spans)),1) if spans else None
    errors=[abs(e["landing_error_ms"]) for e in steps]
    result["median_landing_error_ms"]=float(np.median(errors)) if errors else None
    result["landings_within_100ms"]=sum(e<=100 for e in errors)
    result["events"]=events
    return result


def init_worker():
    global robot
    robot = March()


def trial(task):
    p, seed, length = task
    return robot.rollout(p,seed,0,length)[0]


def explore_one(task):
    # 初筛只跑 2.5 秒（5 拍）。每拍抬高达到 24 mm 后不再加分，同时扣缺失拍数和末帧漂移。
    p, seed = task
    _,a,ok=robot.rollout(p,seed,0,2.5)
    n=len(a)//25
    if not n:
        return -10.
    blocks=a[:n*25,8:10].reshape(n,25,2)
    idx=np.arange(n)
    peaks=blocks[idx,:,idx%2].max(1)
    return (np.minimum(1,peaks/.024).sum() - .8*max(0,5-n) + .25*ok
            - .5*np.linalg.norm(a[-1,6:8]))


def explore():
    OUT.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(8754)
    best=[]
    with mp.get_context("spawn").Pool(8,initializer=init_worker) as pool:
        for gen in range(18):
            pop=np.clip(INITIAL+rng.normal(size=(72,len(INITIAL)))*SPREAD*1.6,LOW,HIGH)
            if best:
                for j in range(58):
                    parent=best[j%len(best)][1]
                    pop[j]=np.clip(parent+rng.normal(size=len(parent))*SPREAD*(.60 if gen<9 else .36),LOW,HIGH)
                pop[-1]=best[0][1]
            scores=pool.map(explore_one,[(p,9000+gen) for p in pop])
            best=sorted(zip(scores,pop),key=lambda x:x[0],reverse=True)[:7]
            print(gen,round(best[0][0],3),np.round(best[0][1],3),flush=True)
            (OUT/"explore.json").write_text(json.dumps(best[0][1].tolist()))


def weights():
    saved=json.loads(input_file(OUT,"policy.json").read_text())
    params=saved["parameters"]
    return np.r_[[params.get(n,INITIAL[i]) for i,n in enumerate(LABELS)],saved.get("timing",[])]


def timing_trial(item):
    p,seed=item
    _,a,ok=robot.rollout(p,seed,0,DURATION)
    m=metrics(a,ok)
    # 校准起步时序时改用落脚事件评分。完成全曲加 1000，每个合格步加 2，合格步中落在 ±100 ms 再加 1。
    # 合格步的绝对误差中位数每 20 ms 扣 1 分。没有合格步时，这个误差项为零。
    return (1000*int(ok)+2*m["qualified_steps"]+m["landings_within_100ms"]
            - (m["median_landing_error_ms"] or 0)/20)


def calibrate():
    params=weights()[:len(LABELS)]
    grid=[(delay,lead_in) for lead_in in (0.,1.,2.) for delay in (0.,.02,.04,.06)]
    with mp.get_context("spawn").Pool(8,initializer=init_worker) as pool:
        scores=np.array(pool.map(timing_trial,[(np.r_[params,delay,lead_in],s) for delay,lead_in in grid
                                              for s in (215,358,486,582)])).reshape(-1,4)
    idx=np.argmax(scores.min(1)+scores.mean(1))
    saved=json.loads(input_file(OUT,"policy.json").read_text())
    saved.update(timing=grid[idx],timing_fields=["delay_seconds","extra_warmup_seconds"],
                 timing_calibration=[dict(timing=g,scores=v.tolist()) for g,v in zip(grid,scores)])
    (OUT/"policy.json").write_text(json.dumps(saved,indent=2))
    print("Selected timing",grid[idx],scores[idx],flush=True)


def refine():
    # 从已有步态出发做局部搜索。训练窗口由 4 秒增至 8、16 秒，每个候选用相同的 4 个种子比较，
    # 再让各代优胜者用另外 5 个种子跑完全曲，按平均分和最差分共同选出步态。
    # Independent voltage / starting poses in every generation expose fragile starts.
    baseline=input_file(OUT,"policy.json").read_text()
    original=json.loads(baseline)
    parents=[weights()[:len(LABELS)]]
    rng=np.random.default_rng(165)
    history=[]
    archive=[parents[0]]
    with mp.get_context("spawn").Pool(8,initializer=init_worker) as pool:
        for gen in range(23):
            length=4. if gen<8 else (8. if gen<16 else 16.)
            candidates=list(parents)
            for i in range(30-len(parents)):
                p=parents[i%len(parents)]
                delta=rng.normal(size=len(p))*SPREAD*(.13 if i%3 else .28)
                delta[17:] *= 2.2
                candidates.append(np.clip(p+delta,LOW,HIGH))
            seeds=rng.integers(2000,9000,4)
            scores=np.array(pool.map(trial,[(p,int(s),length) for p in candidates for s in seeds])).reshape(-1,len(seeds))
            rank=scores.mean(1)+.40*scores.min(1)
            order=np.argsort(rank)[::-1]
            parents=[candidates[i] for i in order[:5]]
            archive.append(parents[0])
            entry=dict(generation=gen,duration=length,best_scores=scores[order[0]].round(2).tolist())
            history.append(entry)
            print(entry,flush=True)
        # Select on five additional full-length runs and only then evaluate held-out runs.
        scores=np.array(pool.map(trial,[(p,s,DURATION) for p in archive for s in (141,242,343,444,545)])).reshape(-1,5)
        p=archive[np.argmax(scores.mean(1)+.5*scores.min(1))]
    for key in ("timing","timing_fields","timing_calibration"):
        original.pop(key,None)
    original.update(parameters=dict(zip(LABELS,p)),refinement=history)
    (OUT/"policy.json").write_text(json.dumps(original,indent=2))


def train():
    OUT.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(4781)
    seed=json.loads(input_file(OUT,"explore.json").read_text())
    mean=np.r_[seed,INITIAL[len(seed):]]
    spread=SPREAD*.56
    winners=[]
    history=[]
    with mp.get_context("spawn").Pool(8,initializer=init_worker) as pool:
        for gen in range(44):
            # 每代在参数边界内生成 48 个候选，用得分最高的 7 个更新均值和搜索宽度。
            # 依次评 3、6、12 秒和整首 32 秒，在每次延长窗口前放宽搜索，以适应连续重心转移。
            length=3. if gen<8 else (6. if gen<17 else (12. if gen<27 else DURATION))
            pop=np.clip(mean+rng.standard_normal((48,len(mean)))*spread,LOW,HIGH)
            pop[0]=mean
            if winners:
                pop[1]=winners[-1]
                for j in range(2,min(12,len(winners)+2)):
                    pop[j]=np.clip(winners[-(j-1)]+rng.normal(size=len(mean))*spread*.55,LOW,HIGH)
            scores=np.array(pool.map(trial,[(p,400+gen,length) for p in pop]))
            elite=pop[np.argsort(scores)[-7:]]
            mean=.18*mean+.82*elite.mean(0)
            spread=np.maximum(.80*elite.std(0)+.20*spread,SPREAD*.13)
            if gen in (7,16,26):
                spread=np.maximum(spread,SPREAD*.43)
            winners.append(elite[-1].copy())
            history.append(dict(generation=gen,seconds=length,best=round(float(scores.max()),3),median=round(float(np.median(scores)),3)))
            print(history[-1],flush=True)
            (OUT/"training-state.json").write_text(json.dumps(dict(leader=winners[-1].tolist(),history=history)))
        finalists=np.array([*winners[-10:],mean])
        scores=np.array(pool.map(trial,[(p,s,DURATION) for p in finalists for s in (667,668,669)])).reshape(-1,3)
        best=finalists[scores.min(1).argmax()]
        # 最后 10 代的优胜者和最终均值都跑 3 次全曲，按各候选的最差分选出要保存的步态。
    (OUT/"policy.json").write_text(json.dumps(dict(parameters=dict(zip(LABELS,best)),method="cross-entropy policy search",history=history),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["train","evaluate","probe","explore","refine","calibrate"])
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.action=="calibrate":
        calibrate()
    elif args.action=="refine":
        refine()
    elif args.action=="explore":
        explore()
    elif args.action=="train":
        train()
    else:
        duck=March()
        results={}
        for s in (range(901,909) if args.action=="evaluate" else [901]):
            score,a,ok=duck.rollout(weights() if args.action=="evaluate" else INITIAL,s,0,DURATION)
            results[s]=metrics(a,ok)
            print(s,round(score,3),{k:v for k,v in results[s].items() if k!="events"},flush=True)
        if args.action=="evaluate":
            (OUT/"evaluation.json").write_text(json.dumps(results,indent=2))
