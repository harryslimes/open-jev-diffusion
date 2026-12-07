"""Visible-label situation reports; bounded last-seen memory, not omniscience."""
import math
from .env import ENEMIES

ITEMS={'Clip':'ammo clip','ClipBox':'ammo box','Shell':'shells','ShellBox':'shell box',
       'Cell':'cells','CellPack':'cell pack','Stimpack':'stimpack','Medikit':'medikit',
       'Shotgun':'shotgun','SuperShotgun':'super shotgun','Chaingun':'chaingun',
       'GreenArmor':'green armour','BlueArmor':'blue armour','HealthBonus':'health bonus',
       'ArmorBonus':'armour bonus'}


def bearing(player,x,y):
    # Doom yaw increases left; this report uses positive = screen right.
    angle=math.degrees(math.atan2(y-player['position_y'],x-player['position_x']))
    return round((player['angle']-angle+180)%360-180,1)


class SituationReport:
    def __init__(self,ttl_ticks=70,max_objects=6):
        self.ttl=ttl_ticks;self.limit=max_objects;self.memory={}

    def reset(self):self.memory.clear()

    def build(self,game_state,player,tick,previous=None):
        width=game_state.screen_buffer.shape[1];visible=[];seen=set()
        for lab in game_state.labels:
            category=str(getattr(lab,'object_category',''))
            if 'corpse' in category.lower() or 'dead' in lab.object_name.lower():
                self.memory.pop(lab.object_id,None);continue
            kind='enemy' if lab.object_name in ENEMIES else ('item' if lab.object_name in ITEMS else None)
            if kind is None or lab.width<=0 or lab.height<=0:continue
            # Labels may have an occluded bounding box; require actual visible pixels.
            if game_state.labels_buffer is not None:
                if (game_state.labels_buffer==lab.value).sum()<4:continue
            x,y=float(lab.object_position_x),float(lab.object_position_y)
            b=bearing(player,x,y);distance=math.hypot(x-player['position_x'],y-player['position_y'])
            overlap=bool(lab.x<=width/2<=lab.x+lab.width)
            if game_state.labels_buffer is not None:
                overlap=bool((game_state.labels_buffer[:,width//2]==lab.value).any())
            entry=dict(id=int(lab.object_id),kind=kind,name=ITEMS.get(lab.object_name,lab.object_name),
                bearing_deg=b,range='near' if distance<160 else ('medium' if distance<400 else 'far'),
                distance_units=round(distance),horizontal_crosshair_overlap=overlap,
                screen_offset=round((lab.x+lab.width/2)/width-.5,3))
            seen.add(lab.object_id);visible.append(entry)
            self.memory[lab.object_id]=(tick,x,y,dict(entry))
        remembered=[]
        for key,(last,x,y,entry) in list(self.memory.items()):
            if tick-last>self.ttl:self.memory.pop(key);continue
            if key not in seen:
                old={k:v for k,v in entry.items() if k not in ('horizontal_crosshair_overlap','screen_offset','bearing_deg','distance_units','range')}
                old.update(last_seen_seconds=round((tick-last)/35,2),last_known_bearing_deg=bearing(player,x,y),position_uncertain=True)
                remembered.append(old)
        visible.sort(key=lambda e:(e['kind']!='enemy',abs(e['bearing_deg'])))
        remembered.sort(key=lambda e:e['last_seen_seconds'])
        # Bound stored history too, not only the rendered report.
        newest=sorted(self.memory,key=lambda k:self.memory[k][0],reverse=True)[:24]
        self.memory={k:self.memory[k] for k in newest}
        return dict(schema='doom-situation-v1',source='privileged visible engine labels; no unseen world objects',
            tick=tick,health=int(player['health']),armour=int(player['armor']),ammo=int(player['selected_weapon_ammo']),
            weapon=int(player['selected_weapon']),bearing_convention='negative LEFT, positive RIGHT, zero ahead',
            visible=visible[:self.limit],remembered=remembered[:self.limit],previous_controls=previous)
