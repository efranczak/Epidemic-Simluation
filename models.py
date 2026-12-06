import numpy as np
import math
from abc import ABC, abstractmethod


class Model(ABC):

    @abstractmethod
    def step(self, dt: float) -> None: ...

    @abstractmethod
    def get_field(self) -> np.ndarray:
        """Returns an array for plotting"""

    def info(self) -> str:
        return ""



class Diffusion(Model):
    def __init__(self, n=100, D=1.0):
        self.u = np.zeros((n, n))
        self.u[n // 2 - 5:n // 2 + 5, n // 2 - 5:n // 2 + 5] = 1.0
        self.D = D
        self.t = 0.0

    def step(self, dt):
        u = self.u
        lap = (np.roll(u, 1, 0) + np.roll(u, -1, 0) +
               np.roll(u, 1, 1) + np.roll(u, -1, 1) - 4 * u)
        self.u = u + self.D * dt * lap
        self.t += dt

    def get_field(self):
        return self.u

    def info(self):
        return f"t = {self.t:.2f}"

class SEIR(Model):
    S_VAL, E_VAL, I_VAL, R_VAL = 0, 1, 2, 3

    __slots__ = ("S", "I", "R", "E", "N", "t",
                 "infectionFactor", "infectionPeroid", "incubationPeroid",
                 "immunityPeroid", "lethality", "naturalLethality",
                 "beta", "gamma", "sigma", "omega", "R0",
                 "center", "gridSize", "visualArrays")

    def __init__(self, S: int, I: int, R: int, E: int,
                 infectionFactor: float, infectionPeroid: float, incubationPeroid: float,
                 immunityPeroid: float, lethality: float, naturalLethality: float):
        self.S, self.E, self.I, self.R = float(S), float(E), float(I), float(R)
        self.N = self.S + self.E + self.I + self.R
        self.t = 0.0

        self.infectionFactor = infectionFactor
        self.infectionPeroid = infectionPeroid
        self.incubationPeroid = incubationPeroid
        self.immunityPeroid = immunityPeroid
        self.lethality = lethality
        self.naturalLethality = naturalLethality

        # Rates (per time unit)
        self.beta = infectionFactor
        self.gamma = 1.0 / infectionPeroid
        self.sigma = 1.0 / incubationPeroid
        self.omega = 1.0 / immunityPeroid if immunityPeroid > 0 else 0.0

        mu, alpha = naturalLethality, lethality
        self.R0 = (self.sigma / (self.sigma + mu)) * (self.beta / (self.gamma + mu + alpha))

        self.center = None
        self.gridSize = math.isqrt(int(self.N))
        self.visualArrays = None

    def step(self, dt: float):
        S, E, I, R, N = self.S, self.E, self.I, self.R, self.N
        beta, sigma, gamma, omega = self.beta, self.sigma, self.gamma, self.omega
        mu, alpha = self.naturalLethality, self.lethality

        infections = beta * I * S / N if N > 0 else 0.0

        dS = mu * N - infections + omega * R - mu * S
        dE = infections - sigma * E - mu * E
        dI = sigma * E - gamma * I - (mu + alpha) * I
        dR = gamma * I - omega * R - mu * R

        self.S = max(S + dS * dt, 0.0)
        self.E = max(E + dE * dt, 0.0)
        self.I = max(I + dI * dt, 0.0)
        self.R = max(R + dR * dt, 0.0)
        self.N = self.S + self.E + self.I + self.R
        self.t += dt

    def SetCenter(self, center: tuple[int, int]):
        self.center = center

    def MapIntoArrays(self, layer: int = 0) -> np.ndarray:
        size = self.gridSize
        total = size * size

        values_order = np.array([self.R_VAL, self.I_VAL, self.E_VAL, self.S_VAL])
        counts = np.clip(np.array([self.R, self.I, self.E, self.S], dtype=float), 0, None)

        if counts.sum() > 0:
            exact = counts / counts.sum() * total
        else:
            exact = np.array([0, 0, 0, total], dtype=float)
        cells = np.floor(exact).astype(int)
        leftover = total - cells.sum()
        cells[np.argsort(exact - cells)[::-1][:leftover]] += 1

        cy, cx = self.center if self.center is not None else (size // 2, size // 2)
        yy, xx = np.indices((size, size))
        dist = (yy - cy) ** 2 + (xx - cx) ** 2
        angle = np.arctan2(yy - cy, xx - cx)
        cell_order = np.lexsort((angle.ravel(), dist.ravel()))

        grid = np.empty(total, dtype=np.int8)
        grid[cell_order] = np.repeat(values_order, cells)
        grid = grid.reshape(size, size)

        if self.visualArrays is None or self.visualArrays.shape[1:] != (size, size):
            self.visualArrays = np.zeros((layer + 1, size, size), dtype=np.int8)
        elif layer >= self.visualArrays.shape[0]:
            extra = np.zeros((layer + 1 - self.visualArrays.shape[0], size, size), dtype=np.int8)
            self.visualArrays = np.concatenate([self.visualArrays, extra])
        self.visualArrays[layer] = grid
        return grid

    def get_field(self):
        return self.MapIntoArrays(0)

    def info(self):
        return (f"t = {self.t:.1f}  R0 = {self.R0:.2f}  "
                f"S={self.S:.0f} E={self.E:.0f} I={self.I:.0f} R={self.R:.0f}")

EMPTY, DEAD = -1, 4

_NEIGHBOR_SHIFTS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                    if (dy, dx) != (0, 0)]


def _neighbor_sum(a: np.ndarray) -> np.ndarray:
    """Suma 8 sąsiadów (sąsiedztwo Moore'a), poza mapą = 0."""
    p = np.pad(a, 1)
    h, w = a.shape
    out = np.zeros_like(a)
    for dy, dx in _NEIGHBOR_SHIFTS:
        out += p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    return out


def _smooth_noise(side: int, rng: np.random.Generator, cell: int = 10) -> np.ndarray:
    """Gładki szum (biliniowo powiększona losowa siatka) w zakresie [0, 1]."""
    n = side // cell + 2
    coarse = rng.random((n, n))
    t = np.linspace(0, n - 1.001, side)
    i0 = t.astype(int)
    f = t - i0
    a = coarse[i0][:, i0]
    b = coarse[i0][:, i0 + 1]
    c = coarse[i0 + 1][:, i0]
    d = coarse[i0 + 1][:, i0 + 1]
    fy, fx = f[:, None], f[None, :]
    return (a * (1 - fy) * (1 - fx) + b * (1 - fy) * fx +
            c * fy * (1 - fx) + d * fy * fx)


def _draw_road(mask: np.ndarray, a, b):
    """Droga 4-spójna (schodkowa) z a do b - szerokość 1 pola."""
    (y, x), (y1, x1) = a, b
    mask[y, x] = True
    dy, dx = abs(y1 - y), abs(x1 - x)
    sy, sx = (1 if y1 > y else -1), (1 if x1 > x else -1)
    err = dx - dy
    while (y, x) != (y1, x1):
        if 2 * err > -dy and x != x1:
            err -= dy
            x += sx
        else:
            err += dx
            y += sy
        mask[y, x] = True


def generate_map(n_people: int, rng: np.random.Generator, road_width: int = 2):
    """
    Zwraca (populated_mask, centers, sizes).
    Liczba zamieszkanych pól == n_people (1 pole = 1 osoba).
    Miejscowości to plamy o różnej wielkości, drogi to ścieżki
    szerokości 1 pola - jedyne przejścia między miejscowościami.
    """
    n_people = max(int(n_people), 1)
    side = max(12, int(math.ceil(math.sqrt(n_people / 0.35))))

    n_towns = int(np.clip(side // 12, 1, 35)) if n_people >= 300 else 1
    min_d = side / math.sqrt(max(n_towns, 1)) * 0.6
    margin = 3 if side > 20 else 1
    centers = []
    tries = 0
    while len(centers) < n_towns and tries < 5000:
        tries += 1
        p = rng.integers(margin, side - margin, 2)
        if all(math.dist(p, c) >= min_d for c in centers):
            centers.append((int(p[0]), int(p[1])))
    centers = np.array(centers)
    sizes = rng.lognormal(0.0, 1.0, len(centers))

    k = len(centers)
    road = np.zeros((side, side), dtype=bool)
    if k > 1:
        dist = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
        in_tree = {0}
        edges = []
        while len(in_tree) < k:
            best = None
            for i in in_tree:
                for j in range(k):
                    if j not in in_tree and (best is None or dist[i, j] < dist[best]):
                        best = (i, j)
            edges.append(best)
            in_tree.add(best[1])
        tree = {frozenset(e) for e in edges}
        extra = sorted(((dist[i, j], i, j) for i in range(k) for j in range(i + 1, k)
                        if frozenset((i, j)) not in tree))
        edges += [(i, j) for _, i, j in extra[:max(1, k // 4)]]

        for i, j in edges:
            a, b = centers[i], centers[j]
            mid = (a + b) / 2
            perp = np.array([-(b - a)[1], (b - a)[0]], dtype=float)
            perp /= np.linalg.norm(perp) + 1e-9
            mid = mid + perp * rng.normal(0, 0.15) * np.linalg.norm(b - a)
            mid = np.clip(np.round(mid), 0, side - 1).astype(int)
            _draw_road(road, tuple(a), tuple(mid))
            _draw_road(road, tuple(mid), tuple(b))

        for _ in range(road_width - 1):
            grown = road.copy()
            grown[1:, :] |= road[:-1, :]
            grown[:, 1:] |= road[:, :-1]
            road = grown

        if road.sum() > 0.6 * n_people: 
            road[:] = False
            centers, sizes = centers[:1], sizes[:1]

    yy, xx = np.indices((side, side))
    radii = np.sqrt(sizes)
    score = np.full((side, side), -np.inf)
    for (cy, cx), r in zip(centers, radii):
        score = np.maximum(score, 1.0 - np.hypot(yy - cy, xx - cx) / (r * side * 0.05))
    score += 0.35 * (_smooth_noise(side, rng) - 0.5)
    for cy, cx in centers:
        score[cy, cx] = np.inf

    populated = road.copy()
    remaining = n_people - int(populated.sum())
    if remaining > 0:
        flat = np.where(~road.ravel(), score.ravel(), -np.inf)
        idx = np.argpartition(-flat, remaining - 1)[:remaining]
        populated.ravel()[idx] = True
    elif remaining < 0:
        idx = np.flatnonzero(populated)
        populated.ravel()[rng.choice(idx, -remaining, replace=False)] = False

    return populated, centers, sizes


class SpatialSEIR(Model):
    """
    Stochastyczny automat komórkowy SEIRS.
    1 zamieszkane pole = 1 osoba. Zakażenie S -> E jest możliwe wyłącznie,
    gdy wśród 8 sąsiadów jest osoba zakażająca (I); każdy taki sąsiad zaraża
    z tempem β. Choroba przechodzi między miejscowościami tylko drogami
    (wąskie gardła szerokości road_width).
    Wartości pól: -1 puste, 0 S, 1 E, 2 I, 3 R, 4 zmarły (pole blokuje drogę).
    """
    S_VAL, E_VAL, I_VAL, R_VAL = 0, 1, 2, 3
    EMPTY, DEAD = EMPTY, DEAD

    def __init__(self, S: int, I: int, R: int, E: int,
                 infectionFactor: float, infectionPeroid: float, incubationPeroid: float,
                 immunityPeroid: float, lethality: float, naturalLethality: float,
                 seed: int | None = None, road_width: int = 2,  p_far: float = 0.0,
                 fear: float = 0.0):
        S, I, R, E = (max(int(v), 0) for v in (S, I, R, E))
        n = max(S + I + R + E, 1)
        if S + I + R + E == 0:
            S = 1

        map_rng = np.random.default_rng(seed)
        self.rng = np.random.default_rng(None if seed is None else seed + 1)
        populated, self.centers, self.sizes = generate_map(n, map_rng, road_width)

        self.grid = np.full(populated.shape, EMPTY, dtype=np.int8)
        cells = np.flatnonzero(populated)
        g = self.grid.ravel()

        k = map_rng.choice(len(self.centers), p=self.sizes / self.sizes.sum())
        cy, cx = self.centers[k]
        cyy, cxx = np.unravel_index(cells, populated.shape)
        order = np.argsort((cyy - cy) ** 2 + (cxx - cx) ** 2, kind="stable")
        outbreak = cells[order[:I + E]]
        map_rng.shuffle(outbreak)
        rest = cells[order[I + E:]]

        g[cells] = self.S_VAL
        g[outbreak[:I]] = self.I_VAL
        g[outbreak[I:]] = self.E_VAL
        g[map_rng.choice(rest, min(R, rest.size), replace=False)] = self.R_VAL

        self.p_far = float(p_far)
        self.fear = float(fear)
        link_rng = np.random.default_rng(None if seed is None else seed + 2)
        has = link_rng.random(cells.size) < self.p_far
        self.far_src = cells[has]
        self.far_dst = link_rng.choice(cells, size=self.far_src.size)

        self.t = 0.0
        self.beta = infectionFactor
        self.gamma = 1.0 / infectionPeroid
        self.sigma = 1.0 / incubationPeroid
        self.omega = 1.0 / immunityPeroid if immunityPeroid > 0 else 0.0
        self.mu, self.alpha = naturalLethality, lethality
        mu, alpha = self.mu, self.alpha
        self.T = self.beta / (self.beta + self.gamma + alpha + mu)
        self.R0 = (8 + self.p_far) * self.T * self.sigma / (self.sigma + mu)
        self._count()

    def _count(self):
        c = np.bincount(self.grid[self.grid >= 0].ravel(), minlength=5)
        self.S, self.E, self.I, self.R, self.D = (int(v) for v in c[:5])
        self.N = self.S + self.E + self.I + self.R

    def step(self, dt: float):
        g = self.grid
        S_, E_, I_, R_ = self.S_VAL, self.E_VAL, self.I_VAL, self.R_VAL
        beta, sigma, gamma, omega = self.beta, self.sigma, self.gamma, self.omega
        mu, alpha = self.mu, self.alpha

        k_inf = _neighbor_sum((g == I_).astype(np.float32))
        k_loc = k_inf

        if self.far_src.size:
            inf = (g == I_).ravel().astype(np.float32)
            k_far = np.zeros(g.size, np.float32)
            k_far[self.far_src] = inf[self.far_dst]
            k_inf = k_inf + k_far.reshape(g.shape)

        contact = np.where(k_loc > 0, 1.0 - self.fear, 1.0)
        rate = beta * dt * k_inf * contact

        r = self.rng.random(g.shape, dtype=np.float32)
        u = self.rng.random(g.shape, dtype=np.float32) 
        new = g.copy()

        isS = g == S_
        new[isS & (r < 1 - np.exp(-rate))] = E_

        tot = sigma + mu
        ev = (g == E_) & (r < 1 - math.exp(-tot * dt))
        new[ev & (u < sigma / tot)] = I_
        new[ev & (u >= sigma / tot)] = S_

        tot = gamma + alpha + mu
        ev = (g == I_) & (r < 1 - math.exp(-tot * dt))
        new[ev & (u < gamma / tot)] = R_
        new[ev & (u >= gamma / tot) & (u < (gamma + alpha) / tot)] = DEAD
        new[ev & (u >= (gamma + alpha) / tot)] = S_
        
        new[(g == R_) & (r < 1 - math.exp(-(omega + mu) * dt))] = S_

        self.grid = new
        self.t += dt
        self._count()

    def get_field(self):
        return self.grid

    def info(self):
        return (f"t = {self.t:.1f}  R0 = {self.R0:.2f}  "
                f"S={self.S} E={self.E} I={self.I} R={self.R}  zmarli={self.D}")
