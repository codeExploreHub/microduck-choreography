"""A 16-bar Ode to Joy arrangement in C, generated from notes at 120 BPM."""
from pathlib import Path
import wave

import numpy as np

BPM = 120
RATE = 48000
BEAT = 60 / BPM
THEME = [
    [(64,1),(64,1),(65,1),(67,1)], [(67,1),(65,1),(64,1),(62,1)],
    [(60,1),(60,1),(62,1),(64,1)], [(64,1.5),(62,.5),(62,2)],
    [(64,1),(64,1),(65,1),(67,1)], [(67,1),(65,1),(64,1),(62,1)],
    [(60,1),(60,1),(62,1),(64,1)], [(62,1.5),(60,.5),(60,2)],
    [(62,1),(62,1),(64,1),(60,1)], [(62,1),(64,.5),(65,.5),(64,1),(60,1)],
    [(62,1),(64,.5),(65,.5),(64,1),(62,1)], [(60,1),(62,1),(55,2)],
    [(64,1),(64,1),(65,1),(67,1)], [(67,1),(65,1),(64,1),(62,1)],
    [(60,1),(60,1),(62,1),(64,1)], [(62,1.5),(60,.5),(60,2)],
]
CHORDS = {"C":(48,52,55),"F":(41,45,48),"G":(43,47,50),"Dm":(50,53,57),"Am":(45,48,52)}
HARMONY = ["C","G","C","G","C","G","F","C","Dm","Am","Dm","G","C","G","F","C"]


def write_song(path: Path):
    assert all(sum(d for _,d in bar)==4 for bar in THEME)
    mix = np.zeros((round(64*BEAT*RATE),2), dtype=np.float32)
    rng = np.random.default_rng(120)

    def add(start, sound, pan):
        i = round(start*RATE)
        n = min(len(sound), len(mix)-i)
        if n>0:
            mix[i:i+n] += sound[:n,None]*np.array([np.sqrt(1-pan),np.sqrt(pan)])

    def tone(start, midi, beats, kind, volume, pan):
        dur = beats*BEAT
        t = np.arange(round((dur+.16)*RATE))/RATE
        f = 440*2**((midi-69)/12)
        w = 2*np.pi*f*t
        release=np.exp(-np.maximum(t-dur,0)/.045)
        if kind=="keys":
            env=(1-np.exp(-t/.006))*(.62*np.exp(-t/.28)+.38*np.exp(-t/1.4))*release
            sound=(np.sin(w+.35*np.exp(-t/.16)*np.sin(2*w))+.28*np.sin(2*w)*np.exp(-t/.36)+.15*np.sin(3*w))*env
        elif kind=="bass":
            sound=(np.sin(w)+.26*np.sin(2*w)+.09*np.sin(3*w))*(1-np.exp(-t/.012))*np.exp(-t/.46)*release
        else:
            sound=(np.sin(w)+.32*np.sin(2.002*w))*(1-np.exp(-t/.025))*np.exp(-t/.35)*release
        add(start,volume*sound,pan)

    for bar,notes in enumerate(THEME):
        pos=4*bar
        for note,duration in notes:
            tone(pos*BEAT,note+12,duration*.93,"keys",.40,.5)
            if bar>=12: tone(pos*BEAT,note,duration*.88,"keys",.12,.39)
            pos+=duration
        chord=CHORDS[HARMONY[bar]]
        for j in range(4):
            s=(4*bar+j)*BEAT
            if j in (0,2):
                tone(s,chord[0]-12+(7 if j==2 else 0),1.4,"bass",.42,.5)
            if j in (1,3):
                for k,note in enumerate(chord):
                    tone(s+.008*k,note+12,.47,"chord",.115,.28+.2*k)
            t=np.arange(int(.19*RATE))/RATE
            if j in (0,2):
                kick=np.sin(2*np.pi*(47*t+2.8*(1-np.exp(-t/.027))))*np.exp(-t/.057)
                add(s,.34*kick,.5)
            else:
                noise=rng.standard_normal(t.size)
                add(s,.095*(noise*.60+np.sin(2*np.pi*185*t))*(1-np.exp(-t/.002))*np.exp(-t/.032),.54)
            for offset in (0,.5):
                h=rng.standard_normal(2500)
                add(s+offset*BEAT,.045*np.diff(h,prepend=h[0])*np.exp(-np.arange(h.size)/(RATE*.012)),.64)
    # Subtle stereo room return and a tail within the last held note.
    dry=mix.copy()
    for delay,amount in ((.081,.075),(.137,.045)):
        n=round(delay*RATE)
        mix[n:]+=amount*dry[:-n,::-1]
    mix[-4800:]*=np.linspace(1,0,4800)[:,None]
    with wave.open(str(path),"wb") as out:
        out.setparams((2,2,RATE,len(mix),"NONE","not compressed"))
        out.writeframes(np.rint(mix*(28900/np.max(np.abs(mix)))).astype("<i2").tobytes())
