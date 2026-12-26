"""Where a followed car most likely is while nothing shows it.

The car went under trees, a bridge or behind a house.  From its speed, from
the ground the camera sees and from the ways other movers took, this keeps a
cloud of possible cars that drive on.  Each frame takes chance away from places
where it would have been seen.  The result is always a prediction and never a
sighting: ``Guess.state`` says which of the two it is, and says ``unknown``
when the cloud no longer means anything.

One line carries both uses of the picture.  With ``road`` the colours of ground
that movers drove over, ``cover`` those of what the car vanished under and
``all`` those of the whole picture, a place that shows the colour c speaks for
the car by  ((1 - h) road(c) + h cover(c)) / all(c),  and the car would be in
plain sight there with the chance  (1 - h) road(c) / ((1 - h) road(c) + h cover(c)).
So ground that looks like road draws the cloud and, unless a mark appears, empties it.

Numbers are in *car lengths* on a ground plane laid out flat again: the picture
at the moment of the loss, with the tilt of the camera taken out as far as the
sizes of the marks show it.  Processor and numpy only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

CELLS, CELL = 160, 0.9          # of the ground map, and their side in car lengths
BINS = 22, 16, 16               # brightness and two colour differences
MATURE = 0.4                    # seconds a new mover must have been there before it is judged


@dataclass
class Guess:
    """One frame's answer, in pixels of that frame."""
    state: str                          # 'seen', 'hidden' (a prediction), 'unknown', 'again' (a mover is it, with ``chance``)
    hidden: float = 0.0                 # seconds since it was last marked
    x: float = float('nan')             # the likeliest place
    y: float = float('nan')
    places: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))        # middles of the cells that hold the chance
    chances: np.ndarray = field(default_factory=lambda: np.zeros(0))            # they add up to 1
    levels: np.ndarray = field(default_factory=lambda: np.zeros(0))             # a region of the share s: the cells with level <= s
    corners: np.ndarray = field(default_factory=lambda: np.zeros((0, 4, 2)))    # of the cells, to draw them
    area: float = 0.0                   # of the 90 % region, square car lengths
    number: int | None = None           # of the mover that is probably it
    chance: float = 0.0                 # that it is
    others: dict = field(default_factory=dict)                                  # every new mover and its chance
    there: tuple = ()                   # place and size of the likeliest of them
    words: str = ''

    def region(self, share=0.9):
        """The cells, as four corners each, that together hold ``share``."""
        return self.corners[self.levels <= share]


def moved(H, p):
    q = p @ H[:2, :2].T + H[:2, 2]
    z = p @ H[2, :2] + H[2, 2]
    return q / np.where(np.abs(z) < 1e-6, 1e-6, z)[:, None], z


def spread(a, axes=(0, 1)):
    for k in axes:
        a = np.moveaxis(a, k, 0)
        b = 2.0 * a
        b[1:] += a[:-1]
        b[:-1] += a[1:]
        a = np.moveaxis(b * 0.25, 0, k)
    return a


# -- plain ways to go on ------------------------------------------------------------
class Kalman:
    """One or several straight-line motions with a chance each (``several``: an
    interacting-multiple-model filter: steady, restless, slowing down)."""
    def __init__(self, several=False, steady=False):
        self.several, self.steady = several, steady
        self.q = np.array([0.03, 0.9, 0.5]) if several else np.array([0.30])        # (car lengths / s^2)^2 s, times (speed / 3)^2
        self.fade = np.array([0.0, 0.0, 0.35]) if several else np.array([0.0])      # speed lost per second
        k = len(self.q)
        self.go = np.array([[0.0, 0.10, 0.05], [0.20, 0.0, 0.10], [0.20, 0.10, 0.0]]) if several else np.zeros((1, 1))
        self.k = k
        self.z = None

    def start(self, state, rng):
        way = state['way']                      # t, x, y in car lengths, oldest first
        self.v0 = max(state['speed'], 0.8)
        if self.steady:
            self.m = np.array([[*state['at'], *state['v']]])
            self.P = np.diag([0.1, 0.1, 0.02, 0.02])[None].copy()
            self.c = np.ones(1)
        else:
            self.m = np.repeat(np.array([[*way[0, 1:], 0.0, 0.0]]), self.k, 0)
            self.P = np.repeat(np.diag([0.3, 0.3, 25.0, 25.0])[None], self.k, 0)
            self.c = np.full(self.k, 1.0 / self.k)
            for a, b in zip(way[:-1], way[1:]):
                self.step(b[0] - a[0], None)
                S = self.P[:, :2, :2] + 0.02 * np.eye(2)
                G = self.P[:, :, :2] @ np.linalg.inv(S)
                d = b[1:] - self.m[:, :2]
                self.m = self.m + np.einsum('kij,kj->ki', G, d)
                self.P = self.P - G @ self.P[:, :2]
                like = np.exp(-0.5 * np.einsum('ki,kij,kj->k', d, np.linalg.inv(S), d)) / np.sqrt(np.linalg.det(S))
                self.c = self.c * (like + 1e-9)
                self.c /= self.c.sum()
        rnd = np.random.default_rng(5)
        self.z = rnd.standard_normal((1024, 4))

    def step(self, dt, world):
        if self.k > 1:
            T = np.eye(self.k) * (1.0 - self.go.sum(1) * dt)[:, None] + self.go * dt
            mix = self.c[:, None] * T
            c = mix.sum(0)
            mix = mix / c
            m = mix.T @ self.m
            d = self.m[:, None] - m[None]
            self.P = np.einsum('ij,iab->jab', mix, self.P) + np.einsum('ij,ija,ijb->jab', mix, d, d)
            self.m, self.c = m, c
        F = np.repeat(np.eye(4)[None], self.k, 0)
        keep = np.exp(-self.fade * dt)
        F[:, 0, 2] = F[:, 1, 3] = dt
        F[:, 2, 2] = F[:, 3, 3] = keep
        self.m = np.einsum('kij,kj->ki', F, self.m)
        self.P = F @ self.P @ F.transpose(0, 2, 1)
        if self.steady:                         # a circle that grows with the way gone
            self.P[:, [0, 1], [0, 1]] += 2 * (0.35 * self.v0) ** 2 * dt * max(world.t, 0.1)
        else:
            q = self.q * (max(float(np.hypot(*self.m[0, 2:])), 1.0) / 3.0) ** 2
            for i, j, k in ((0, 0, dt ** 3 / 3), (0, 2, dt ** 2 / 2), (2, 2, dt)):
                self.P[:, i, j] += q * k
                self.P[:, i + 1, j + 1] += q * k
                if i != j:
                    self.P[:, j, i] += q * k
                    self.P[:, j + 1, i + 1] += q * k
        return 1.0

    def cloud(self):
        L = np.linalg.cholesky(self.P + 1e-6 * np.eye(4))
        p = np.concatenate([m + self.z @ l.T for m, l in zip(self.m, L)])
        return p[:, :2], p[:, 2:], np.repeat(self.c / len(self.z), len(self.z))


# -- a cloud of cars that drive ----------------------------------------------------
class Drivers:
    """A particle filter whose particles are drivers: they keep to ground that
    speaks for a car, slow down for bends, turn off and stop now and then."""
    turn_rate = 1 / 32.0        # turn-offs tried per car length
    stop_rate = 0.035           # per second
    keeps = 0.6                 # share that goes on as it went
    shift = 1 / 14.0            # changes of the wanted speed per second
    lead, near = 1.5, 0.1
    steer, faith = 0.6, 0.15    # how strongly the ground ahead steers, and how much being on it counts per car length
    sight = 1.6                 # marks per second of a car in plain sight
    late = 0.45                 # seconds until the tracker reports one

    def __init__(self, count=1600, ground=True, denied=True, ahead=True):
        self.n, self.ground, self.denied, self.ahead = count, ground, denied, ahead and ground

    def start(self, state, rng):
        n, self.rng = self.n, rng
        v = max(state['speed'], 0.3)
        a = math.atan2(state['v'][1], state['v'][0])
        z = rng.standard_normal((7, n))
        self.x, self.y = state['at'][0] + 0.25 * z[0], state['at'][1] + 0.25 * z[1]
        self.a = a + 0.05 * z[2]
        self.bend = state['bend'] + 0.012 * z[3]                    # radians per car length
        self.v = np.maximum(v * (1 + 0.06 * z[4]), 0.05)
        # Most keep their speed, some go back to the one they had, or that others have here.
        u = rng.random(n)
        self.cruise = np.where(u < self.keeps, v * np.exp(0.07 * z[5]), np.where(u < self.keeps + 0.2, max(state['cruise'], v) * np.exp(0.1 * z[5]),
                               v * np.exp(np.abs(0.45 * z[5]))))
        self.cruise = np.maximum(self.cruise, 0.4)
        self.free = self.cruise.copy()
        self.left = np.zeros(n)         # radians still to turn at a junction
        self.wait = np.zeros(n)         # seconds it still stands
        self.stop = np.zeros(n, bool)   # it is braking to a stop
        self.open = np.zeros(n)         # seconds in plain sight
        self.w = np.full(n, 1.0 / n)
        self.fans = np.radians([-24.0, -12.0, -5.0, 0.0, 5.0, 12.0, 24.0]).astype(np.float32)
        for k in ('x', 'y', 'a', 'bend', 'v', 'cruise', 'free', 'left', 'wait', 'open'):
            setattr(self, k, getattr(self, k).astype(np.float32))

    def step(self, dt, world):
        n, rng = self.n, self.rng
        u = rng.random((4, n), np.float32)
        z = rng.standard_normal((3, n), np.float32)
        ds = self.v * dt
        # what the driver wants
        new = (u[0] < self.turn_rate * ds) & (self.left == 0)
        if new.any():
            i = np.nonzero(new)[0]
            by = np.radians(90 + 22 * z[0, i]) * np.where(u[1, i] < 0.5, -1, 1)
            if self.ahead:              # a turn-off is taken as readily as it leads on, against going straight
                x, y, a = self.x[i], self.y[i], self.a[i]
                one, two = world.leads(x + 2 * np.cos(a + by), y + 2 * np.sin(a + by), a + by), world.leads(x + 2 * np.cos(a), y + 2 * np.sin(a), a)
                by = np.where(rng.random(len(i)) * (one + two) < one, by, 0.0)
            else:
                by = np.where(rng.random(len(i)) < 0.5, by, 0.0)
            self.left[i] = by
        stop = (u[2] < self.stop_rate * dt) & (self.wait <= 0)
        self.stop |= stop
        change = u[3] < dt * self.shift
        self.cruise = np.where(change, self.free * np.where(z[1] < -0.6, 0.6, np.exp(0.15 * z[1])), self.cruise)
        turning = self.left != 0
        slow = 2.2 / np.sqrt(np.abs(self.bend) * 6.0 + 0.05)          # the speed a bend allows
        goal = np.minimum(self.cruise, np.where(turning, 1.3, slow))
        goal = np.where(self.stop | (self.wait > 0), 0.0, goal)
        self.v = np.maximum(self.v + np.clip(goal - self.v, -0.9 * dt, 0.5 * dt), 0.0)
        halt = self.stop & (self.v < 0.05)
        self.wait = np.where(halt, -3.5 * np.log(u[1] + 1e-6), np.maximum(self.wait - dt, 0.0))
        self.stop &= ~halt
        ds = self.v * dt
        # turning off, and the bend of the road
        bit = np.clip(self.left, -0.75 * ds, 0.75 * ds)
        self.left = np.where(np.abs(self.left) < 0.02, 0.0, self.left - bit)
        self.bend = self.bend * np.exp(-ds / 14.0) + 0.013 * np.sqrt(ds) * z[2]
        self.a = self.a + bit + self.bend * ds
        if self.ground:
            some = np.nonzero(ds > 0)[0]
            some = some[rng.random(len(some), np.float32) < np.minimum(1.0, 2.0 * ds[some])]        # one look ahead every half car length
            if len(some):
                a = self.a[some, None] + self.fans
                c, s = np.cos(a), np.sin(a)
                x, y = self.x[some, None], self.y[some, None]
                if self.ahead:
                    score = np.log(world.leads(x + 2.7 * c, y + 2.7 * s, a)) * self.lead + world.speaks(x + 1.5 * c, y + 1.5 * s) * self.near + self.prior
                else:
                    score = sum(world.speaks(x + d * c, y + d * s) for d in (1.5, 3.0, 5.0)) * (self.steer / 3.0) + self.prior
                score = np.exp(score - score.max(1, keepdims=True))
                run = np.cumsum(score, 1)
                pick = (run < rng.random((len(some), 1), np.float32) * run[:, -1:]).sum(1)
                turn = self.fans[np.minimum(pick, len(self.fans) - 1)]
                self.a[some] += 0.5 * turn
                self.bend[some] += 0.02 * turn
        self.x += ds * np.cos(self.a)
        self.y += ds * np.sin(self.a)
        # what speaks for and against it
        gone = 1.0
        if self.ground:
            e = world.speaks(self.x, self.y)
            w = self.w * np.exp(self.faith * e * np.minimum(ds + 0.05 * dt, 1.0))
            self.w = w / w.sum()
        if self.denied:
            clear = world.clear(self.x, self.y)
            self.open = np.where(clear > 0.5, self.open + dt, np.maximum(self.open - 2 * dt, 0.0))
            rate = self.sight * clear * (self.open > self.late) * np.where(self.v > 0.15, 1.0, 0.6)
            w = self.w * np.exp(-rate * dt)
            gone = float(w.sum())
            self.w = w / gone
        if 1.0 / float(self.w @ self.w) < 0.5 * n:
            at = np.searchsorted(np.cumsum(self.w), (np.arange(n) + rng.random()) / n)
            at = np.minimum(at, n - 1)
            for k in ('x', 'y', 'a', 'bend', 'v', 'cruise', 'free', 'left', 'wait', 'stop', 'open'):
                setattr(self, k, getattr(self, k)[at])
            self.w = np.full(n, 1.0 / n)
        return gone

    prior = -0.25 * (np.array([-24.0, -12.0, -5.0, 0.0, 5.0, 12.0, 24.0], np.float32) / 5.0) ** 2

    def cloud(self):
        v = np.stack([self.v * np.cos(self.a), self.v * np.sin(self.a)], 1)
        return np.stack([self.x, self.y], 1), v, self.w


# -- what the camera shows of the ground --------------------------------------------
class World:
    """A map around the place of the loss: what speaks for a car there, and where it would be in plain sight."""
    def __init__(self, heading):
        self.t = 0.0
        self.low = np.asarray(heading) * (0.22 * CELLS * CELL) - 0.5 * CELLS * CELL
        g = (np.arange(CELLS) + 0.5) * CELL
        yy, xx = np.meshgrid(g, g, indexing='ij')
        self.p = np.stack([xx.ravel(), yy.ravel()], 1) + self.low
        self.logs = np.zeros(CELLS * CELLS, np.float32)
        self.open = np.zeros(CELLS * CELLS, np.float32)
        self.seen = np.zeros(CELLS * CELLS, bool)
        self.flow = np.full(CELLS * CELLS, -9.0, np.float32)
        self.turn = 0
        self.prepare()

    # Where a road can go on.  ``far[d, j, i]`` is high if from this place, heading
    # d, one can drive on over ground that speaks for a car, for as far as that
    # can be seen.  Each round of ``think`` hands the value one step back, so a
    # road that comes out of a wood draws the cloud from the inside of the wood.
    WAYS = np.array([(2, 0), (2, 1), (1, 1), (1, 2), (0, 2), (-1, 2), (-1, 1), (-2, 1), (-2, 0), (-2, -1), (-1, -1), (-1, -2), (0, -2), (1, -2), (1, -1), (2, -1)])
    pull, end, keep_on, side = 0.35, 0.02, 0.86, 0.06

    def prepare(self):
        n = CELLS // 2
        self.far = np.full((16, n, n), 0.3, np.float32)
        T = np.zeros((16, 16), np.float32)
        for d in range(16):
            T[d, d] = self.keep_on
            T[d, (d + 1) % 16] = T[d, (d - 1) % 16] = self.side
            for k in (3, 4, 5):
                T[d, (d + k) % 16] = T[d, (d - k) % 16] = (1 - self.keep_on - 2 * self.side) / 6
        self.bends = T
        self.on = None

    def think(self, rounds=2):
        n = CELLS // 2
        if rounds == 0:
            return
        if self.on is None or self.turn % 3 == 0:
            e = np.where(self.flow > 0, np.maximum(self.logs, self.flow), self.logs).reshape(CELLS, CELLS)
            e = 0.25 * (e[::2, ::2] + e[1::2, ::2] + e[::2, 1::2] + e[1::2, 1::2])
            top = max(float(np.quantile(e, 0.995)), 0.5)
            e = np.pad(np.minimum(e - top, 0.0), 2, constant_values=-0.6 * top - 0.3)
            self.on = np.empty((16, n, n), np.float32)
            for d, (a, b) in enumerate(self.WAYS):
                long = 2 * CELL * math.hypot(a, b)
                u, v = (a + (a > 0)) // 2, (b + (b > 0)) // 2       # the cell halfway
                self.on[d] = np.exp(self.pull * long * 0.5 * (e[2 + b:2 + b + n, 2 + a:2 + a + n] + e[2 + v:2 + v + n, 2 + u:2 + u + n]))
        for _ in range(rounds):
            f = np.pad(self.far, ((0, 0), (2, 2), (2, 2)), constant_values=0.2)
            step = np.stack([f[d, 2 + b:2 + b + n, 2 + a:2 + a + n] for d, (a, b) in enumerate(self.WAYS)]) * self.on
            self.far = (1 - self.end) * (self.bends @ step.reshape(16, -1)).reshape(16, n, n) + self.end

    def leads(self, x, y, a):
        """How well it goes on from here with heading ``a``."""
        i = ((x - self.low[0]) * (0.5 / CELL)).astype(np.int32)
        j = ((y - self.low[1]) * (0.5 / CELL)).astype(np.int32)
        n = CELLS // 2
        out = (i < 0) | (j < 0) | (i >= n) | (j >= n)
        d = np.mod(a * (8 / math.pi), 16.0)
        k = d.astype(np.int32)
        r = d - k
        at = np.where(out, 0, j * n + i)
        f = self.far.reshape(16, -1)
        return np.where(out, 0.2, (1 - r) * f[k % 16, at] + r * f[(k + 1) % 16, at])

    def cell(self, x, y):
        i = ((x - self.low[0]) * (1 / CELL)).astype(np.int32)
        j = ((y - self.low[1]) * (1 / CELL)).astype(np.int32)
        out = (i < 0) | (j < 0) | (i >= CELLS) | (j >= CELLS)
        return np.where(out, 0, j * CELLS + i), out

    def speaks(self, x, y):
        c, out = self.cell(x, y)
        return np.where(out, 0.0, np.maximum(self.logs[c], self.flow[c]))

    def clear(self, x, y):
        c, out = self.cell(x, y)
        return np.where(out, 0.0, self.open[c])


class Colours:
    """How often each colour was seen: on driven ground, and anywhere."""
    def __init__(self):
        self.road, self.all, self.cover = (np.zeros(int(np.prod(BINS)), np.float64) for _ in range(3))
        self.table = None

    @staticmethod
    def index(c):
        b, g, r = c[:, 0], c[:, 1], c[:, 2]
        y = np.minimum((b + 2 * g + r) * (1 / 48.0), BINS[0] - 1).astype(np.int32)
        u = np.clip((r - b) * 0.1 + 8.0, 0, BINS[1] - 1).astype(np.int32)
        v = np.clip((2 * g - r - b) * 0.1 + 8.0, 0, BINS[2] - 1).astype(np.int32)
        return (y * BINS[1] + u) * BINS[2] + v

    def add(self, name, c):
        h = getattr(self, name)
        h *= 0.998
        np.add.at(h, self.index(c), 1.0)

    def smooth(self, name):
        h = spread(spread(getattr(self, name).reshape(BINS), (0, 1, 2)), (0, 1, 2)).ravel()
        return h / max(h.sum(), 1e-9)

    def make(self, h=0.45):
        """The two tables of the head of this file, by colour."""
        every = self.smooth('all') + 2e-5
        road = self.smooth('road') if self.road.sum() > 30 else every
        cover = self.smooth('cover') if self.cover.sum() > 8 else every
        trust = 0.93                                    # the rest: any colour at all
        a, b = (1 - h) * road, h * (0.75 * cover + 0.25 * every)
        both = trust * (a + b) + (1 - trust) * every
        self.table = np.log(both / every).astype(np.float32), (a / (a + b + 1e-9) * trust).astype(np.float32)
        self.road_like = road / every
        return self.table


class HiddenCar:
    """Feed it every frame: ``update(stamp, tracks, motion, shape, picture)``.

    ``tracks`` are ``one_vision_tracks.Seen``; ``motion`` maps the last frame's
    pixels to this one; ``shape`` is (height, width) of the frame the tracks are
    in; ``picture`` the BGR frame in any size, or None."""
    SURE = 0.95                 # chance at which a new mover is called the same car
    HOLDS = 0.4                 # seconds that chance must hold
    STEADY = 0.8                # or this much on average over about a second
    ENOUGH = 30.0               # seconds after which nothing is claimed any more
    SLIGHT = 0.1                # what never looked like a thing is this much less likely to be hidden and to come out
    crowd = 12.0                # how much denser others are on a road than its colour says
    WIDE = 2600.0               # square car lengths of the 90 % region at which that is so too

    def __init__(self, way='drivers', seed=0, levels=None, **options):
        self.way, self.options, self.rng = way, options, np.random.default_rng(seed)
        self.levels_by = levels or LEVELS.get(way)
        self.number = None
        self.reset()

    def reset(self):
        self.colours = Colours()
        self.alike = None                       # number -> log ratio: does it look like the hidden one, by another measure
        self.weak = ()                          # numbers of marks that are probably nothing: they may be it, and show no road
        self.drive = np.zeros((0, 8))           # x, y, x and y a moment later, that moment, number, size, time
        self.last = {}                          # number -> time, x, y, vx, vy, size, colour, first time
        self.stamp, self.learnt = None, -1e9
        self.born, self.came, self.strong, self.since = 0, 0, set(), None       # movers that turned up, all marks that did, and since when they are counted
        self._drop()

    def _drop(self):
        self.trail = np.zeros((0, 3))           # of the followed car: time, x, y
        self.look = []                          # its colours
        self.size = None
        self.seen = None                        # when it was last marked
        self.lost = None
        self.known = set()

    def follow(self, number):
        if number != self.number:
            self.number = number
            self._drop()

    def release(self):
        self.follow(None)

    # -- bookkeeping ---------------------------------------------------------------
    def _carry(self, motion=None):
        """The laid-out ground follows the camera; in front of the horizon is where the car is."""
        if motion is not None:
            self.to = self.to @ np.linalg.inv(motion)
        self.back = np.linalg.inv(self.to)
        z = float(self.back[2] @ (*self.middle, 1.0))
        z = z if abs(z) > 1e-9 else 1e-9
        self.back /= z
        self.to *= z

    def _colour(self, picture, shape, x, y, size):
        """Mean colour of a few points around each place, n x 3."""
        k = picture.shape[1] / shape[1]
        r = np.maximum(0.16 * np.asarray(size) * k, 0.5)
        x, y = (np.asarray(x) + 0.5) * k - 0.5, (np.asarray(y) + 0.5) * k - 0.5
        total = 0.0
        h, w = picture.shape[:2]
        for a, b in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            i, j = np.clip(np.rint(y + b * r), 0, h - 1).astype(np.int32), np.clip(np.rint(x + a * r), 0, w - 1).astype(np.int32)
            total = total + picture[i, j].astype(np.float32)
        return total * 0.25

    def _remember(self, stamp, tracks, motion, shape, picture):
        h, w = shape
        if motion is not None:
            if len(self.drive):
                a, za = moved(motion, self.drive[:, :2])
                b, zb = moved(motion, self.drive[:, 2:4])
                self.drive[:, :2], self.drive[:, 2:4] = a, b
                self.drive[:, 6] *= np.sqrt(np.clip(np.linalg.det(motion) / np.maximum(zb, 0.1) ** 3, 0.01, 100.0))
                self.drive = self.drive[(za > 0.1) & (zb > 0.1) & (np.abs(a[:, 0] - w / 2) < 3 * w) & (np.abs(a[:, 1] - h / 2) < 3 * h)]
            if self.last:
                keys = list(self.last)
                v = np.array([self.last[k][1:5] for k in keys])
                p, z = moved(motion, v[:, :2])
                q, _ = moved(motion, v[:, :2] + 0.1 * v[:, 2:])
                o, _ = moved(motion, np.array([self.last[k][9:11] for k in keys]))
                scale = np.sqrt(abs(np.linalg.det(motion[:2, :2]))) / z
                for i, k in enumerate(keys):
                    e = self.last[k]
                    e[1:5] = [*p[i], *((q[i] - p[i]) * 10.0)]
                    e[5] *= float(scale[i]) if z[i] > 0.1 else 1.0
                    e[9:11] = o[i].tolist()
            if len(self.trail):
                self.trail[:, 1:] = moved(motion, self.trail[:, 1:])[0]
        now = [t for t in tracks if not t.coasting]
        rows = []
        for t in now:
            e = self.last.get(t.id)
            if e is None:
                self.last[t.id] = e = [stamp, t.x, t.y, t.vx, t.vy, t.size, [], stamp - t.age, stamp, t.x, t.y]
                if self.since is not None and t.age < 1.0:
                    self.came += 1                      # everything new, and below what is believed
            else:
                if stamp - e[8] >= 0.25:
                    p = np.array([[e[1], e[2]]])
                    if t.id not in self.weak:
                        rows.append([e[9], e[10], t.x, t.y, stamp - e[8], t.id, t.size, stamp])
                    e[8], e[9], e[10] = stamp, t.x, t.y
                e[0:6] = [stamp, t.x, t.y, t.vx, t.vy, 0.8 * e[5] + 0.2 * t.size]
            if t.id not in self.weak and t.id not in self.strong:
                self.strong.add(t.id)
                if self.since is not None and t.age < 1.5:
                    self.born += 1
        if rows:
            self.drive = np.vstack([self.drive, rows])[-1500:]
        if len(self.last) > 150:
            for k in sorted(self.last, key=lambda k: self.last[k][0])[:40]:
                if k != self.number:
                    del self.last[k]
        if picture is None or 0 <= stamp - self.learnt < 0.09:
            return
        self.learnt = stamp
        # the colours of ground that was driven over a while ago, of any ground, and of the cars
        old = self.drive[self.drive[:, 7] < stamp - 0.7][-600:]
        if len(old):
            old = old[self.rng.integers(0, len(old), 48)]
            ok = (old[:, 0] > 2) & (old[:, 0] < w - 3) & (old[:, 1] > 2) & (old[:, 1] < h - 3)
            for t in tracks:
                ok &= np.hypot(old[:, 0] - t.x, old[:, 1] - t.y) > 1.4 * t.size
            old = old[ok]
            if len(old):
                self.colours.add('road', self._colour(picture, shape, old[:, 0], old[:, 1], old[:, 6]))
        size = np.median([t.size for t in now]) if now else 0.02 * w
        self.colours.add('all', self._colour(picture, shape, self.rng.uniform(0, w, 96), self.rng.uniform(0, h, 96), size))
        if now:
            c = self._colour(picture, shape, [t.x for t in now], [t.y for t in now], [0.6 * t.size for t in now])
            for t, k in zip(now, c):
                self.last[t.id][6] = self.last[t.id][6][-11:] + [k]

    def _lay_flat(self, x, y, size):
        """Pixels -> ground in car lengths.  How the marks' sizes change over the
        picture tells the horizon."""
        # A drone holds its camera level and looks down, so the ground grows towards
        # the lower edge: that is where the search starts.
        first, sure = np.array([0.0, 0.012]), np.array([1 / 0.003 ** 2, 1 / 0.016 ** 2])
        a = first.copy()
        d = self.drive[-500:]
        if len(d) > 12:
            p, s, who = (d[:, 2:4] - (x, y)) / size, np.log(np.maximum(d[:, 6] / size, 0.05)), d[:, 5]
            _, who = np.unique(who, return_inverse=True)
            n = np.bincount(who)
            theta = 1.0 - np.sqrt(0.02 / (0.02 + n * 0.05))     # each mover has a size of its own
            mean = lambda v: (np.bincount(who, v) / n * theta)[who]
            for _ in range(4):
                w = np.maximum(1.0 + p @ a, 0.2)
                A = 1.5 * p / w[:, None]
                r = s - 1.5 * np.log(w) + A @ a
                B = np.column_stack([A[:, 0] - mean(A[:, 0]), A[:, 1] - mean(A[:, 1]), 1.0 - theta[who]])
                r = r - mean(r)
                N = B.T @ B / 0.025 + np.diag([*sure, 1 / 0.3 ** 2])
                a = np.linalg.solve(N, B.T @ r / 0.025 + np.append(first * sure, 0.0))[:2]
                a[1] = min(max(a[1], 0.0), 0.08)
        T = np.array([[1 / size, 0, -x / size], [0, 1 / size, -y / size], [0, 0, 1.0]])
        return np.array([[1, 0, 0], [0, 1, 0], [a[0], a[1], 1.0]]) @ T

    def _vanish(self, stamp, shape, picture):
        """It is not marked any more: what is known of it at this moment."""
        self.lost = self.seen
        t = self.trail
        size = float(np.median(self.size))
        G = self._lay_flat(t[-1, 1], t[-1, 2], size)
        p, _ = moved(G, t[:, 1:])
        when = t[:, 0] - t[-1, 0]
        def line(span):
            m = when >= -span
            if m.sum() < 3 or np.ptp(when[m]) < 0.15:
                return None
            k = when[m] - when[m].mean()
            v = k @ p[m] / (k @ k)
            return p[m].mean(0) - v * when[m].mean(), v
        near = line(0.9) or line(3.0)
        if near is None:                                    # hardly seen at all: what the tracker says of it
            e = self.last[self.number]
            q, _ = moved(G, np.array([[e[1], e[2]], [e[1] + 0.1 * e[3], e[2] + 0.1 * e[4]]]))
            near = q[0], (q[1] - q[0]) * 10.0
        at, v = near
        far = line(5.0) or near
        speed = float(np.hypot(*v))
        run = np.hypot(*np.diff(p[::max(len(p) // 12, 1)], axis=0).T).sum() / max(-when[0], 0.3) if len(p) > 12 else speed
        early = when < -1.0
        bend = 0.0
        if early.sum() > 4 and speed > 0.5:
            back = p[(when > -3.2) & (when < -1.6)]
            if len(back) > 3:
                b = back[-1] - back[0]
                if np.hypot(*b) > 0.8:
                    turn = math.atan2(b[0] * v[1] - b[1] * v[0], b @ v)
                    bend = float(np.clip(turn / max(speed * 1.95, 1.0), -0.12, 0.12))
        every = max(1, len(t) // 30)
        state = dict(at=at, v=v, speed=speed, cruise=max(run, speed), bend=bend, way=np.column_stack([when, p])[::-1][::every][::-1])
        self.to, self.middle = G, at
        self._carry()
        self.world = World(v / max(speed, 1e-6))
        self.filter = {'steady': lambda **k: Kalman(steady=True), 'kalman': Kalman, 'several': lambda **k: Kalman(several=True, **k),
                       'drivers': Drivers}[self.way](**self.options)
        self.filter.start(state, self.rng)
        self.speed = max(speed, 0.5)
        self.heading = v / max(speed, 1e-6)
        self.time = self.lost
        self.left = 1.0                                 # chance that it is still hidden, as far as the marks missed say
        self.runs = {}                                  # new movers: how well each fits
        self.gone = {}                                  # other cars that vanished
        self.colours.cover[:] = 0
        self.unit = size
        if picture is not None:
            self._cover(shape, picture)
        self.colours.make()
        self._others_ways(self.drive)

    def _cover(self, shape, picture):
        """The colours just ahead of the place where it vanished, road left out."""
        d = self.rng.uniform((0.6, -0.8), (4.0, 0.8), (64, 2))
        n = np.array([-self.heading[1], self.heading[0]])
        q, z = moved(self.back, d[:, :1] * self.heading + d[:, 1:] * n)
        ok = (z > 0) & (q[:, 0] > 1) & (q[:, 0] < shape[1] - 2) & (q[:, 1] > 1) & (q[:, 1] < shape[0] - 2)
        if ok.any():
            c = self._colour(picture, shape, q[ok, 0], q[ok, 1], self.unit)
            self.colours.make()
            c = c[self.colours.road_like[self.colours.index(c)] < 3.0]
            if len(c):
                self.colours.add('cover', c)

    def _others_ways(self, rows):
        """Ground that movers drove over is road, whatever it looks like."""
        if not len(rows) or self.worn <= 0:
            return
        _, who = np.unique(rows[:, 5], return_inverse=True)         # what only flickered up somewhere proves no road
        far = np.bincount(who, np.hypot(rows[:, 2] - rows[:, 0], rows[:, 3] - rows[:, 1])) / self.unit
        rows = rows[(far[who] > 8.0) & (rows[:, 5] != self.number)]
        if not len(rows):
            return
        W, u = self.world, np.linspace(0, 1, 9)[:, None, None]
        p = rows[:, :2] + u * (rows[:, 2:4] - rows[:, :2])
        q, z = moved(self.to, p.reshape(-1, 2))
        for a, b in ((0, 0), (0.7, 0), (-0.7, 0), (0, 0.7), (0, -0.7)):
            c, out = W.cell(q[:, 0] + a, q[:, 1] + b)
            W.flow[c[~out & (z > 0)]] = self.worn

    worn = 1.0

    def _look(self, shape, picture):
        """A part of the map again, from this picture."""
        W = self.world
        parts = 4 if W.turn < 4 else 8
        part = slice(W.turn % parts, None, parts)
        W.turn += 1
        q, z = moved(self.back, W.p[part])
        x, y = q[:, 0], q[:, 1]
        ok = (z > 0) & (x > 2) & (x < shape[1] - 3) & (y > 2) & (y < shape[0] - 3)
        at = np.arange(CELLS * CELLS)[part][ok]
        if len(at) == 0:
            return
        c = self.colours.index(self._colour(picture, shape, x[ok], y[ok], self.unit * 1.2))
        logs, clear = self.colours.table
        new, k = W.seen[at], 0.35
        W.logs[at] = np.where(new, W.logs[at] + k * (logs[c] - W.logs[at]), logs[c])
        W.open[at] = np.where(new, W.open[at] + k * (clear[c] - W.open[at]), clear[c])
        W.seen[at] = True

    # -- a mover that comes out --------------------------------------------------------
    def _fits(self, x, v):
        """How likely the hidden car is at this place with this speed, per (car length)^4 / s^2."""
        p, q, w = self.filter.cloud()
        a, b = 0.9 ** 2, (0.25 + 0.22 * self.speed) ** 2
        d = ((p - x) ** 2).sum(1) / a + ((q - v) ** 2).sum(1) / b
        near = d < 40
        r = (1.5 + 0.35 * self.speed * self.world.t) ** 2
        s = (0.5 + 0.6 * self.speed) ** 2
        wide = math.exp(-0.5 * ((x - self.middle) ** 2).sum() / r - 0.5 * (v ** 2).sum() / s) / (r * s)
        return (0.92 * float(w[near] @ np.exp(-0.5 * d[near])) / (a * b) + 0.08 * wide) / (2 * math.pi) ** 2

    def _like(self, one, other):
        """Log ratio: the same car's colour, against anybody's.  Every colour of the one is held against every
        colour of the other: a light car with a dark roof has two."""
        if len(one) < 3 or len(other) < 1:
            return 0.0
        a, b = np.array(one[-12:], np.float64), np.array(other[-8:], np.float64)
        same = float(np.exp(-0.5 * ((a[:, None] - b) ** 2).sum(2) / 230.0).mean()) / 230.0 ** 1.5
        apart = ((b - 115.0) ** 2).sum(1)
        some = float((0.7 * np.exp(-0.5 * apart / 3025.0) / 3025.0 ** 1.5 + 0.3 * 15.75 / 256.0 ** 3).mean())
        # Three cars out of four are white, grey or black: to look alike says little then.
        middle = np.median(a, 0)
        return min(max(math.log(same + 1e-30) - math.log(some), -4.0), 1.5 if middle.max() - middle.min() < 25.0 else 3.0)

    @staticmethod
    def _large(s):
        """Log ratio by size, ``s``: log of its size in lengths of the hidden car.  From the marks of painted cars in
        22 real flights: the same car is mostly within a tenth and now and then half as large again or as small; what
        else turns up is another car, or a scrap a third as large."""
        bell = lambda m, w: math.exp(-0.5 * ((s - m) / w) ** 2) / w
        return math.log((0.75 * bell(0.0, 0.2) + 0.25 * bell(0.0, 0.5) + 1e-9) / (0.5 * bell(0.05, 0.45) + 0.5 * bell(-1.0, 0.8) + 1e-9))

    def _rates(self, stamp):
        """New movers a second so far: those that show a road, and all."""
        flown = 0.0 if self.since is None else max(stamp - self.since, 0.0)
        return [(n + 1.0) / (flown + 8.0) for n in (self.born, self.came)]

    def _judge(self, stamp, tracks, shape):
        h, w = shape
        quad, _ = moved(self.to, np.array([[0, 0], [w, 0], [w, h], [0, h]], float))
        x, y = quad.T
        area = max(0.5 * abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)), 100.0)
        rates = self._rates(stamp)
        out = {}
        for t in tracks:
            if t.coasting or t.id in self.known or t.age < MATURE or stamp - t.age < self.lost - 0.25:
                continue
            if t.id not in self.runs:
                q, _ = moved(self.to, np.array([[t.x, t.y], [t.x + 0.1 * t.vx, t.y + 0.1 * t.vy]]))
                x, v = q[0], (q[1] - q[0]) * 10.0
                mine = self._fits(x, v) * 1.6
                wide = 2.0 * self.speed + 1.5
                # Others come out where roads are, not anywhere.
                road = float(np.max(self.world.speaks(x[0] + np.array([0, 1, -1, 0, 0]), x[1] + np.array([0, 0, 0, 1, -1]))))
                away = self.crowd * math.exp(min(max(road, 0.0), 2.5)) / area / (math.pi * wide ** 2)
                rivals = []
                for k, e in self.last.items():          # other cars that vanished could be this one as well
                    gap = stamp - e[0]
                    if k == self.number or k in self.runs or k in self.taken or not MATURE < gap < 25.0 or e[0] - e[7] < 0.5:
                        continue
                    p, z = moved(self.to, np.array([[e[1], e[2]], [e[1] + 0.1 * e[3], e[2] + 0.1 * e[4]]]))
                    if z[0] <= 0:
                        continue
                    u = (p[1] - p[0]) * 10.0
                    s = float(np.hypot(*u))
                    if s < 0.2:
                        continue
                    u1 = u / s
                    d = x - p[0]
                    along, side = d @ u1, d[0] * u1[1] - d[1] * u1[0]
                    sa, ss = 1.0 + 0.30 * s * gap, 1.0 + 0.16 * s * gap
                    dv = 0.3 + 0.35 * s
                    f = math.exp(-0.5 * ((along - 0.92 * s * gap) / sa) ** 2 - 0.5 * (side / ss) ** 2 - 0.5 * ((v - u) ** 2).sum() / dv ** 2)
                    rivals.append((0.7 * 1.6 * f * (1.0 if k in self.strong else self.SLIGHT) / ((2 * math.pi) ** 2 * sa * ss * dv ** 2), e[6], k))
                self.runs[t.id] = [mine, away, self.left, [], rivals]
            mine, away, left, sizes, rivals = self.runs[t.id]
            theirs = {k: f * math.exp(self._like(look, self.last[t.id][6])) for f, look, k in rivals if k not in self.taken or self.taken[k] == t.id}
            away = away * rates[t.id in self.weak] + sum(theirs.values())
            q, z = moved(self.to, np.array([[t.x, t.y], [t.x + 1.0, t.y], [t.x, t.y + 1.0]]))
            scale = math.sqrt(abs(np.linalg.det(q[1:] - q[0])))
            sizes.append(math.log(max(t.size * scale, 0.05)))
            del sizes[:-20]
            s = float(np.mean(sizes))
            log = max(self._large(s), -4.0) + self._like(self.look, self.last[t.id][6]) + (0.0 if self.alike is None else self.alike(t.id))
            mine *= math.exp(log)
            out[t.id] = mine / (away + 1e-12), max(self.left / max(left, 1e-6), 0.04)
            if theirs:                                      # surely one of the others: that one is not in there any more
                k = max(theirs, key=theirs.get)
                if theirs[k] > 12.0 * (away - theirs[k] + mine) and k not in self.taken:
                    self.taken[k] = t.id
        if not out:
            return {}
        total = sum(v for v, _ in out.values()) + min(s for _, s in out.values())
        return {k: float(min(v / total, 0.99)) for k, (v, _) in out.items()}       # never certain

    # -- the answer --------------------------------------------------------------------
    share_out = 0.05

    def _shape(self):
        """The cloud on a grid: cells, their chances, and the share of the smallest region each belongs to."""
        p, _, w = self.filter.cloud()
        mid = w @ p
        off = p - mid
        wide = math.sqrt(max(float(w @ (off ** 2).sum(1)), 0.25))
        c = max(0.8, wide / 9.0)
        n = 56
        low = mid - 0.5 * n * c
        ij = ((p - low) / c).astype(np.int32)
        ok = ((ij >= 0) & (ij < n)).all(1)
        m = np.bincount(ij[ok, 1] * n + ij[ok, 0], w[ok], n * n).reshape(n, n)
        for _ in range(1 if self.world.t < 7.0 else 2):
            m = spread(m)
        share_out = self.share_out
        # A small share for all that the cloud leaves out.
        g = (np.arange(n) + 0.5) * c
        xx, yy = g + low[0], g + low[1]
        r = 1.5 + 0.45 * self.speed * self.world.t
        far = np.exp(-0.5 * ((xx - self.middle[0]) / r) ** 2) * np.exp(-0.5 * ((yy - self.middle[1]) / r) ** 2)[:, None]
        m = (1 - share_out) * m / max(m.sum(), 1e-12) + share_out * far / max(far.sum(), 1e-12)
        flat = m.ravel()
        order = np.argsort(-flat)
        run = np.cumsum(flat[order])
        level = np.empty_like(flat)
        level[order] = run - 0.5 * flat[order]
        self.grid = low, c, n, level, flat
        # The likeliest place: the middle of the best patch about as wide as a region that matters.
        soft = spread(spread(m)) if wide > 2.0 else m
        k = int(np.argmax(soft))
        best = np.array([xx[k % n], yy[k // n]])
        close = ((p - best) ** 2).sum(1) < (2.0 * c + 0.25 * wide) ** 2
        if close.any():
            best = (w[close] @ p[close]) / w[close].sum()
        return best, flat, level, c, xx, yy

    def level_at(self, x, y):
        """The smallest region that holds this place of the present picture, 0 to 1 (before the correction ``LEVELS``)."""
        low, c, n, level, _ = self.grid
        q = moved(self.to, np.array([[x, y]], float))[0][0]
        i, j = np.floor((q - low) / c).astype(int)
        return float(level[j * n + i]) if 0 <= i < n and 0 <= j < n else 1.0

    def chance_at(self, x, y):
        """Chance per square car length at this place of the present picture."""
        low, c, n, _, flat = self.grid
        i, j = np.floor((moved(self.to, np.array([[x, y]], float))[0][0] - low) / c).astype(int)
        return float(flat[j * n + i]) / c ** 2 if 0 <= i < n and 0 <= j < n else 0.0

    def corrected(self, level):
        """The share a region of this size really held on the tuning scenes."""
        if self.levels_by is None:
            return level
        t, raw50, raw90 = self.levels_by
        now = math.log(max(self.world.t, 0.3))
        a, b = np.interp(now, np.log(t), raw50), np.interp(now, np.log(t), raw90)
        return np.interp(level, [0.0, a, b, 1.0], [0.0, 0.5, 0.9, 1.0])

    def update(self, stamp, tracks, motion, shape, picture=None):
        first = self.stamp is None
        dt = 0.0 if first else stamp - self.stamp
        self.stamp = stamp
        if first or motion is None:
            if not first:                                   # all of it is measured on the ground, which nobody follows any more
                self.drive, self.last, self.trail = np.zeros((0, 8)), {}, np.zeros((0, 3))
            if not first and self.lost is not None:
                hid = stamp - self.lost
                self._drop()
                return Guess('unknown', hid, words='The camera jumped: nobody knows where it is by now')
            motion = None
        if self.lost is not None:
            self._carry(motion)
        self._remember(stamp, tracks, motion, shape, picture)
        if self.since is None:
            self.since = stamp
        if self.number is None:
            return None
        mine = next((t for t in tracks if t.id == self.number and not t.coasting), None)
        if mine is not None:
            self.lost = None
            self.seen = stamp
            self.trail = np.vstack([self.trail, [stamp, mine.x, mine.y]])
            self.trail = self.trail[self.trail[:, 0] > stamp - 6.0]
            self.size = ([] if self.size is None else self.size[-14:]) + [mine.size]
            if len(self.last[self.number][6]):
                self.look = self.look[-29:] + [self.last[self.number][6][-1]]
            self.known = {t.id for t in tracks}
            return Guess('seen', 0.0, mine.x, mine.y)
        if self.seen is None or not len(self.trail):
            return Guess('unknown', words='Not seen yet, or not since the camera jumped')
        fresh = self.lost is None
        if fresh:
            self._vanish(stamp, shape, picture)
            self.taken, self.firm, self.mean = {}, {}, {}
            self.known |= {t.id for t in tracks if stamp - t.age < self.lost - 0.25}
        W = self.world
        if picture is not None and not fresh:           # the first frame has enough to do
            if W.turn < 6:
                self._cover(shape, picture)
                self.colours.make()
            self._look(shape, picture)
            if W.turn % 5 == 0:
                self._others_ways(self.drive[self.drive[:, 7] > stamp - 1.0])
            if getattr(self.filter, 'ahead', False):
                W.think(3 if W.turn < 14 else 2 * (W.turn % 2))
        hid = stamp - self.lost
        while self.time < stamp - 1e-6:
            step = min(stamp - self.time, 0.25)
            self.time += step
            W.t = self.time - self.lost
            self.left *= self.filter.step(step, W)
        others = self._judge(stamp, tracks, shape)
        p, _, w = self.filter.cloud()
        self.middle = w @ p
        best, flat, level, c, xx, yy = self._shape()
        true = self.corrected(level)
        some = np.nonzero(true <= 0.97)[0]
        n = len(xx)
        mid = np.stack([xx[some % n], yy[some // n]], 1)
        h = 0.5 * c
        box = (mid[:, None] + np.array([[-h, -h], [h, -h], [h, h], [-h, h]])).reshape(-1, 2)
        q, z = moved(self.back, np.vstack([best[None], mid, box]))
        k = len(some)
        ok = (z[1:k + 1] > 0) & (z[k + 1:].reshape(-1, 4) > 0).all(1)
        area = float((true <= 0.9).sum()) * c * c
        guess = Guess('hidden', hid, float(q[0, 0]), float(q[0, 1]), q[1:k + 1][ok], flat[some][ok] / max(flat[some][ok].sum(), 1e-12), true[some][ok],
                      q[k + 1:].reshape(-1, 4, 2)[ok], area, others=others)
        if others:
            number = max(others, key=others.get)
            guess.number, guess.chance = number, others[number]
            guess.there = next(((t.x, t.y, t.size) for t in tracks if t.id == number), ())
            self.firm = {k: self.firm.get(k, stamp) for k, v in others.items() if v >= self.SURE}
            a = 1.0 - math.exp(-max(dt, 0.0) / 0.6)
            self.mean = {k: self.mean.get(k, 0.0) + a * (v - self.mean.get(k, 0.0)) for k, v in others.items()}
            if guess.chance >= self.SURE and stamp - self.firm[number] >= self.HOLDS - 1e-6 or min(guess.chance, self.mean[number]) >= self.STEADY:
                guess.state, guess.words = 'again', 'Probably the same car, %d %%' % round(100 * guess.chance)
                return guess
        if hid > self.ENOUGH or area > self.WIDE:
            guess.state, guess.words = 'unknown', 'Hidden for %d s: nobody knows where it is by now' % hid
        else:
            guess.words = 'Hidden for %.0f s, a guess and not a sighting' % hid
        return guess


# How large a region really holds the car: seconds hidden, and the share of its own
# chance a region must have to hold it 50 % and 90 % of the time.  From 600
# made-up scenes.
LEVELS = {
    'steady': ((1.0, 2.0, 5.0, 10.0, 16.0), (0.13, 0.09, 0.23, 0.43, 0.64), (0.28, 0.37, 0.85, 0.92, 0.985)),
    'kalman': ((1.0, 2.0, 5.0, 10.0, 16.0), (0.26, 0.21, 0.35, 0.49, 0.49), (0.45, 0.69, 0.95, 0.94, 0.95)),
    'several': ((1.0, 2.0, 5.0, 10.0, 16.0), (0.31, 0.26, 0.40, 0.49, 0.48), (0.46, 0.75, 0.94, 0.945, 0.97)),
    'drivers': ((1.0, 2.0, 5.0, 10.0, 16.0), (0.24, 0.28, 0.54, 0.52, 0.42), (0.47, 0.82, 0.91, 0.885, 0.92)),
}
