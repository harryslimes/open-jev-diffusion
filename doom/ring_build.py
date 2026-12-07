"""Generate original UDMF/ACS ring arena; requires pinned ZDoom ACC compiler."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import struct
import subprocess

ACC_REVISION='bdb9bc4d2c5aee7ca3ff8da985d73aaf83af0557'


def offsets(seed):
    angles=[-75,75,-120,120,-170,170]
    random.Random(seed).shuffle(angles)
    return angles


def build(folder,seed,acc,includes,radius=320,health=1):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    angles=offsets(seed)
    source='''#include "zcommon.acs"
global int 1:wave;
global int 2:relative;
global int 3:complete;
global int 4:targetx;
global int 5:targety;
int bearings[6] = {BEARINGS};
script 1 ENTER {
    Thing_ChangeTID(0, 1);
    ClearInventory(); GiveInventory("Pistol",1); SetWeapon("Pistol");
    SetAmmoCapacity("Clip",1000000); GiveInventory("Clip",1000000);
    wave=0; complete=0;
    for(int i=0;i<6;i++) {
        int angle=GetActorAngle(1) + bearings[i]*65536/360;
        targetx=FixedMul(cos(angle),320.0);
        targety=FixedMul(sin(angle),320.0);
        relative=bearings[i]*65536;
        if(!Spawn("RingTarget",targetx,targety,0.0,100,((angle>>8)+128)&255)) {
            complete=-1.0; terminate;
        }
        wave=(i+1)*65536;
        while(GetActorProperty(100,APROP_Health)>0) { Delay(1); }
        Thing_Remove(100);
    }
    complete=1.0;
}
'''.replace('BEARINGS',','.join(map(str,angles))).replace('320.0',f'{radius}.0')
    (folder/'arena.acs').write_text(source)
    subprocess.run([str(acc),'-i',str(includes),str(folder/'arena.acs'),str(folder/'behavior.o')],check=True)
    text='namespace = "ZDoom";\n'
    vertices=[(-512,-512),(-512,512),(512,512),(512,-512)]
    for x,y in vertices:text+=f'vertex {{ x={x}.0; y={y}.0; }}\n'
    text+='sector { heightfloor=0; heightceiling=192; texturefloor="FLOOR0_1"; textureceiling="CEIL1_1"; lightlevel=208; }\n'
    for i in range(4):
        text+='sidedef { sector=0; texturemiddle="STARTAN3"; }\n'
        text+=f'linedef {{ v1={i}; v2={(i+1)%4}; sidefront={i}; blocking=true; }}\n'
    text+='thing { x=0.0; y=0.0; angle=0; type=1; skill1=true; skill2=true; skill3=true; skill4=true; skill5=true; single=true; coop=true; dm=true; }\n'
    decorate='''actor RingTarget : DoomImp {
 Health 1
 Speed 0
 PainChance 0
 +DONTTHRUST
 States {
 Spawn:
  TROO A -1
  Stop
 See:
  TROO A -1
  Stop
 Pain:
  TROO A -1
  Stop
 }
}
'''.replace('Health 1',f'Health {health}')
    lumps=[('DECORATE',decorate.encode()),('MAP01',b''),('TEXTMAP',text.encode()),
        ('BEHAVIOR',(folder/'behavior.o').read_bytes()),('SCRIPTS',source.encode()),('ENDMAP',b'')]
    data=bytearray();directory=bytearray()
    for name,contents in lumps:
        directory+=struct.pack('<ii8s',12+len(data),len(contents),name.encode().ljust(8,b'\0'));data+=contents
    wad=struct.pack('<4sii',b'PWAD',len(lumps),12+len(data))+data+directory
    (folder/'arena.wad').write_bytes(wad)
    manifest=dict(seed=seed,bearings=angles,radius=radius,fov_degrees=90,spawn_center_min_degrees=75,
        target_health=health,targets=6,ammo_reserve=1000000,acc_revision=ACC_REVISION,
        wad_sha256=hashlib.sha256(wad).hexdigest(),source_sha256=hashlib.sha256(source.encode()).hexdigest())
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--acc',type=Path,required=True);p.add_argument('--includes',type=Path,required=True)
    p.add_argument('--radius',type=int,default=320);p.add_argument('--health',type=int,default=1)
    p.add_argument('--seeds',nargs='+',type=int,default=[3100,3101,3102]);a=p.parse_args()
    for seed in a.seeds:build(a.output/str(seed),seed,a.acc,a.includes,a.radius,a.health)
