"""Collect training snapshots and measure incremental fold/plastic activity on a 1 mm can."""
import argparse
from pathlib import Path

import numpy as np

from dent_displacement_replay import OUT, TRACE, can, run

STUDY = OUT / 'local_pod_ecm'
PERIOD = .0005
# Shell midsurface normals on opposite sides of an edge rotate with the
# structure; their mutual angle measures bending without counting rigid motion.
def edge_angles(x, quads, n_circ):
    corners = x[quads]
    normal = np.cross(corners[:,2]-corners[:,0], corners[:,3]-corners[:,1])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    normals = normal.reshape(-1, n_circ, 3)
    def angle(a,b):
        return np.arctan2(np.linalg.norm(np.cross(a,b),axis=2), (a*b).sum(axis=2))
    across = angle(normals, np.roll(normals,-1,axis=1))
    up = np.zeros_like(across)
    up[:-1] = angle(normals[:-1], normals[1:])
    return across, up


class Snapshots:
    def __init__(self, folder, training):
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.training = training
        self.time = []
        self.travel = []
        self.masks = []
        self.stats = []
        self.maps = {}
        self.next_time = PERIOD
        with np.load(TRACE) as archive:
            self.end = archive['t'][-1]
        self.capacity = int(np.ceil(self.end/PERIOD)) + 1

    def __call__(self, world, engine, t, travel):
        if t < self.next_time and t < self.end-1e-12:
            return
        self.next_time += PERIOD
        q = world.m.quads
        if not self.time:
            self.previous_ep = np.zeros((engine.E,engine.nip), np.float32)
            self.previous_angles = edge_angles(world.x_init,q,world.n_circ)
        ep = engine.ep.numpy().reshape(engine.E,engine.nip)
        x = engine.positions()
        angles = edge_angles(x,q,world.n_circ)
        dep = np.max(ep-self.previous_ep,axis=1)
        dphi, dz = [np.abs(a-b) for a,b in zip(angles,self.previous_angles)]
        hinge = np.maximum(dphi,np.roll(dphi,1,axis=1))
        hinge = np.maximum(hinge,dz)
        hinge[1:] = np.maximum(hinge[1:],dz[:-1])
        deg = np.rad2deg(hinge).ravel()
        contact = np.zeros(len(x),dtype=bool)
        for body, center, rotation in zip(world.m.bodies,engine.body_positions(),world._R):
            local = np.abs((x-center) @ rotation)-body.half
            sd = np.linalg.norm(np.maximum(local,0),axis=1)+np.minimum(local.max(1),0)-body.radius
            contact |= sd <= .5*world.m.node_thick + .001
        near = contact[q].any(axis=1)
        yielding = dep >= .001
        folding = deg >= 2.
        mask = yielding | folding | near
        self.masks.append(mask)
        self.stats.append([yielding.mean(), folding.mean(), near.mean(), mask.mean(),
                           ((dep>=.0005)|(deg>=1.)|near).mean(),
                           ((dep>=.002)|(deg>=4.)|near).mean()])
        if self.training:
            for name,values in [('v',engine.v.numpy()), ('w',engine.w.numpy()), ('fem',engine.fem.numpy())]:
                if name not in self.maps:
                    self.maps[name] = np.lib.format.open_memmap(self.folder/(name+'.npy'),mode='w+',dtype=np.float32,
                            shape=(self.capacity,)+values.shape)
                self.maps[name][len(self.time)] = values
        self.time.append(t)
        self.travel.append(travel)
        self.previous_ep = ep.copy()
        self.previous_angles = angles
        if t >= self.end - 1e-12:
            for a in self.maps.values():
                a.flush()
            np.savez_compressed(self.folder/'activity.npz',time=self.time,travel=self.travel,mask=self.masks,
                                stats=self.stats,columns=['plastic','fold','near_hand','union','sensitive','strict'])


def collect(name, offset, training):
    folder = STUDY/name
    observer = Snapshots(folder,training)
    run('fine',1,True,options={'offset_mm':(0.,0.,offset)},observe=observer,output=folder)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=['train_high','train_low','reference'])
    name=parser.parse_args().name
    collect(name,{'train_high':1.,'train_low':-1.,'reference':0.}[name],name!='reference')
