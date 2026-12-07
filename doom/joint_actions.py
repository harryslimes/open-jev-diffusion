"""Typed, bounded simultaneous movement / yaw / trigger controls."""
from dataclasses import dataclass

MOVES=['STAY','FORWARD','BACKWARD','STRAFE_LEFT','STRAFE_RIGHT']
TURNS=[0,-2,2,-6,6,-30,30]


def fire_guard(action,report):
    """Veto only; never initiate fire or choose movement/target direction."""
    if not action.fire:return None
    if report['ammo']<=0:return 'no ammo'
    if abs(action.turn_degrees)>2:return 'turn too large during trigger pulse'
    if not any(e['kind']=='enemy' and e['horizontal_crosshair_overlap'] and abs(e['bearing_deg'])<=5 for e in report['visible']):
        return 'no currently visible aligned enemy'
    return None


@dataclass(frozen=True)
class JointAction:
    move:str='STAY'
    turn_degrees:int=0
    fire:bool=False

    def __post_init__(self):
        if self.move not in MOVES or self.turn_degrees not in TURNS or type(self.fire) is not bool:raise ValueError('Invalid joint action')

    def controls(self,phase):
        if not 0<=phase<4:raise ValueError('Action phase outside four-tick window')
        return [self.turn_degrees/4,int(self.fire and phase==0),
            int(self.move=='FORWARD'),int(self.move=='BACKWARD'),
            int(self.move=='STRAFE_LEFT'),int(self.move=='STRAFE_RIGHT')]
