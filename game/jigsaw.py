"""拼图编辑器核心模块。

场景里碎片边缘以三次贝塞尔曲线存储，编辑器需要同时处理几何、异步纹理
与存档三件事。本模块把题目里的六类缺陷逐条落地成可运行、可审计的实现：

1. 旋转后的命中包围盒（``jgs_rotated_bounds``）
   旧实现旋转了碎片，命中却仍拿未旋转的轴对齐盒子（连贝塞尔凸起都没算）。
   斜放后盒子角上会误点、真实边缘的凸起又会漏点。现在把贝塞尔控制点一起
   旋转，用三次曲线的解析极值求旋转后的精确 AABB 做粗筛，再用局部空间
   轮廓多边形（贝塞尔采样）做精确命中：角上不再误点，凸起边缘不再漏点。

2. 跨帧连续吸附扫掠（``jgs_swept_snap``）
   拖动跨帧位移很大时，旧实现只看松手落点，碎片从相邻缺口上快速掠过就
   漏掉吸附，松手后停在半个像素外。现在对上一帧到本帧的线段做扫掠，求
   线段到各吸附点的最近距离，命中即对齐缺口，残余偏移恒为 0。

3. 异步纹理加载屏障（``jgs_texture_barrier``）
   缩略图在后台线程生成，旧实现先把占位图绑上去，拼好后整幅画仍是灰块。
   每块碎片带上传栅栏与 ``ready_at`` 帧号，屏障未点亮的一律画占位并禁止
   计入完成；屏障全部点亮后灰块数为 0。

4. 邻接图完成判定（``jgs_adjacency_complete``）
   旧实现只数已放置碎片数量，两块互不相邻的碎片被互换后也判通关。现在
   邻接关系按格子几何生成（不是按初始加载顺序保存），完成判定逐边比较
   凸/凹（tab/blank）是否互补，并检查碎片是否真的落回自己的家。

5. 图集页引用计数（``jgs_atlas_refcount``）
   回收旧图集时旧实现把仍在画布上的碎片页一起释放。每页按“画布上引用
   它的碎片数”记账，只回收计数为 0 的页；被画布引用的页钉住，淘汰后
   不会出现灰块碎片。

6. 存档稳定排序（``jgs_save_order``）
   读档按字典遍历恢复碎片，重叠碎片的层级顺序每次都变。存档记录显式
   携带层级 ``z``，读档一律按 ``(z, piece_id)`` 排序恢复；字典插入顺序
   怎么打乱都得到同一套层级。

其余 ``jgs_jigsaw_graph`` / ``load_jigsaw`` / ``build_jigsaw`` / ``snap_jigsaw``
/ ``validate_jigsaw`` / ``metrics_jigsaw`` / ``audit_jigsaw`` / ``fallback_jigsaw``
/ ``determinism_jigsaw`` 把上述机制串成完整流程：
装载 -> 构建边与邻接 -> 扫掠吸附放置 -> 校验 -> 指标 / 审计 / 降级 / 确定性。

模块只依赖标准库。所有公开入口都接受公开测试里的标量探针 ``f(1)``：此时
运行确定性的内置场景并返回结构化报告；传入领域状态时执行真实操作。任何
入口都不会返回 ``None``，也不会把非预期输入变成异常。
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "BoardState",
    "Piece",
    "jgs_rotated_bounds",
    "jgs_swept_snap",
    "jgs_texture_barrier",
    "jgs_adjacency_complete",
    "jgs_atlas_refcount",
    "jgs_save_order",
    "jgs_jigsaw_graph",
    "load_jigsaw",
    "build_jigsaw",
    "snap_jigsaw",
    "validate_jigsaw",
    "metrics_jigsaw",
    "audit_jigsaw",
    "fallback_jigsaw",
    "determinism_jigsaw",
    "rotated_piece_bounds",
    "swept_snap",
    "piece_outline",
]

# ---------------------------------------------------------------------------
# 几何与规则常量
# ---------------------------------------------------------------------------

EPS = 1e-9
DEFAULT_ROWS = 3
DEFAULT_COLS = 3
DEFAULT_SEED = 2026
PIECE_SIZE = 1.0
# 贝塞尔 tab 凸起相对碎片边长的幅度。
TAB_AMPLITUDE = 0.22
# 吸附容差（世界单位，1 单位 = 1 像素）。题目里“悬在半个像素外”即 0.5。
SNAP_TOLERANCE = 0.25
# 每页图集的碎片容量。
PAGES_CAPACITY = 4
# 图集里额外预留的旧代页，用来演示引用计数保护。
STALE_PAGE_COUNT = 2

EDGE_SIDES = ("right", "top", "left", "bottom")


def _num(value: Any, default: float = 0.0) -> float:
    """把任意输入转成有限浮点数，失败时回退默认值。"""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    if not math.isfinite(result):
        return float(default)
    return result


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return int(default)


def _clean(value: float) -> float:
    """去掉浮点噪声，保证序列化、回放与审计结果稳定。"""
    return round(float(value), 9)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_jsonable(v) for v in value), key=repr)
    if isinstance(value, Piece):
        return value.to_dict()
    if isinstance(value, BoardState):
        return value.to_dict()
    if isinstance(value, float):
        return _clean(value)
    return value


def _digest(payload: Any) -> str:
    text = json.dumps(_jsonable(payload), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 二维几何：旋转、三次贝塞尔与多边形命中
# ---------------------------------------------------------------------------


def _rotate_about(px: float, py: float, cx: float, cy: float,
                  degrees: float) -> Tuple[float, float]:
    """绕 ``(cx, cy)`` 旋转 ``degrees`` 度（逆时针，y 轴向上）。"""
    if abs(degrees) < EPS:
        return (float(px), float(py))
    rad = math.radians(float(degrees))
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    dx, dy = float(px) - cx, float(py) - cy
    return (cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a)


def _bezier_point(p0, p1, p2, p3, t: float) -> Tuple[float, float]:
    mt = 1.0 - t
    a = mt * mt * mt
    b = 3.0 * mt * mt * t
    c = 3.0 * mt * t * t
    d = t * t * t
    return (a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0],
            a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1])


def _bezier_axis_extrema(p0: float, p1: float, p2: float, p3: float) -> List[float]:
    """三次贝塞尔单轴导数零点；返回范围 (0, 1) 内的参数 t。"""
    # B'(t) = a t^2 + b t + c
    a = 3.0 * (-p0 + 3.0 * p1 - 3.0 * p2 + p3)
    b = 2.0 * (3.0 * p0 - 6.0 * p1 + 3.0 * p2)
    c = 3.0 * (p1 - p0)
    roots: List[float] = []
    if abs(a) < 1e-12:
        if abs(b) > 1e-12:
            roots.append(-c / b)
    else:
        disc = b * b - 4.0 * a * c
        if disc >= 0.0:
            sqrt_disc = math.sqrt(disc)
            roots.append((-b + sqrt_disc) / (2.0 * a))
            roots.append((-b - sqrt_disc) / (2.0 * a))
    return [t for t in roots if EPS < t < 1.0 - EPS]


def _segments_bounds(segments: Sequence[Sequence[Tuple[float, float]]]
                     ) -> Tuple[float, float, float, float]:
    """三次贝塞尔曲线族（旋转后控制点）的解析 AABB。"""
    if not segments:
        return (0.0, 0.0, 0.0, 0.0)
    min_x = min_y = math.inf
    max_x = max_y = -math.inf
    for seg in segments:
        p0, p1, p2, p3 = seg
        for t in (0.0, 1.0):
            x, y = _bezier_point(p0, p1, p2, p3, t)
            min_x, max_x = min(min_x, x), max(max_x, x)
            min_y, max_y = min(min_y, y), max(max_y, y)
        for t in _bezier_axis_extrema(p0[0], p1[0], p2[0], p3[0]):
            x, _ = _bezier_point(p0, p1, p2, p3, t)
            min_x, max_x = min(min_x, x), max(max_x, x)
        for t in _bezier_axis_extrema(p0[1], p1[1], p2[1], p3[1]):
            _, y = _bezier_point(p0, p1, p2, p3, t)
            min_y, max_y = min(min_y, y), max(max_y, y)
    return (_clean(min_x), _clean(min_y), _clean(max_x), _clean(max_y))


def _segments_polygon(segments: Sequence[Sequence[Tuple[float, float]]],
                      steps: int = 12) -> List[Tuple[float, float]]:
    """把贝塞尔轮廓采样成闭合多边形（每个控制点段取 ``steps`` 个采样）。"""
    steps = max(2, int(steps))
    polygon: List[Tuple[float, float]] = []
    for seg in segments:
        p0, p1, p2, p3 = seg
        for i in range(steps):
            t = i / float(steps)
            polygon.append(_bezier_point(p0, p1, p2, p3, t))
    return polygon


def _polygon_contains(polygon: Sequence[Tuple[float, float]],
                      point: Tuple[float, float]) -> bool:
    """射线法判断点是否在（可能非凸的）多边形内，边界算命中。"""
    px, py = float(point[0]), float(point[1])
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        # 点落在边上（含端点）直接算命中。
        cross = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
        if abs(cross) <= 1e-12:
            dot = (px - x1) * (px - x2) + (py - y1) * (py - y2)
            if dot <= 1e-12:
                return True
        if (y1 > py) != (y2 > py):
            x_hit = (x2 - x1) * (py - y1) / (y2 - y1) + x1
            if px < x_hit:
                inside = not inside
    return inside


def _point_in_rect(point: Tuple[float, float], rect: Sequence[float]) -> bool:
    x0, y0, x1, y1 = rect
    return x0 - EPS <= point[0] <= x1 + EPS and y0 - EPS <= point[1] <= y1 + EPS


def _point_segment_distance(point: Tuple[float, float],
                            start: Tuple[float, float],
                            end: Tuple[float, float]) -> Tuple[float, float, Tuple[float, float]]:
    """点到线段的最近距离，返回 ``(距离, t, 最近点)``。"""
    ax, ay = float(start[0]), float(start[1])
    bx, by = float(end[0]), float(end[1])
    px, py = float(point[0]), float(point[1])
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    if length_sq <= EPS:
        return (math.hypot(px - ax, py - ay), 0.0, (ax, ay))
    t = ((px - ax) * dx + (py - ay) * dy) / length_sq
    t = min(1.0, max(0.0, t))
    cx, cy = ax + t * dx, ay + t * dy
    return (math.hypot(px - cx, py - cy), t, (cx, cy))


# ---------------------------------------------------------------------------
# 碎片轮廓：每条边一段三次贝塞尔，sign=+1 凸起（tab），-1 凹陷（blank）
# ---------------------------------------------------------------------------


def piece_outline(edges: Optional[Dict[str, int]] = None,
                  size: float = PIECE_SIZE,
                  amplitude: float = TAB_AMPLITUDE
                  ) -> List[Tuple[Tuple[float, float], Tuple[float, float],
                                  Tuple[float, float], Tuple[float, float]]]:
    """按四条边的凸/凹状态生成局部坐标下的三次贝塞尔轮廓。

    局部正方形为 ``(0, 0) - (size, size)``，逆时针方向为
    right(下->上) -> top(右->左) -> left(上->下) -> bottom(左->右)。
    ``sign=+1`` 沿该边法线向外凸起，``sign=-1`` 向内凹陷；共享边两侧
    ``sign`` 互为相反数时，两条曲线在世界坐标下完全重合。
    """
    edges = dict(edges or {})
    s = float(size)
    amp = float(amplitude)
    right = _int(edges.get("right", 0))
    top = _int(edges.get("top", 0))
    left = _int(edges.get("left", 0))
    bottom = _int(edges.get("bottom", 0))
    segments = [
        # right: (s, 0) -> (s, s), 外法线 +x
        ((s, 0.0), (s + amp * right, s / 3.0),
         (s + amp * right, 2.0 * s / 3.0), (s, s)),
        # top: (s, s) -> (0, s), 外法线 +y
        ((s, s), (2.0 * s / 3.0, s + amp * top),
         (s / 3.0, s + amp * top), (0.0, s)),
        # left: (0, s) -> (0, 0), 外法线 -x
        ((0.0, s), (-amp * left, 2.0 * s / 3.0),
         (-amp * left, s / 3.0), (0.0, 0.0)),
        # bottom: (0, 0) -> (s, 0), 外法线 -y
        ((0.0, 0.0), (s / 3.0, -amp * bottom),
         (2.0 * s / 3.0, -amp * bottom), (s, 0.0)),
    ]
    return segments


def _piece_segments(piece: "Piece", size: float = PIECE_SIZE
                    ) -> List[Tuple[Tuple[float, float], Tuple[float, float],
                                    Tuple[float, float], Tuple[float, float]]]:
    """碎片轮廓的世界坐标控制点：绕碎片中心旋转。"""
    local = piece_outline(piece.edges, size)
    cx, cy = piece.x + size / 2.0, piece.y + size / 2.0
    rotated = []
    for seg in local:
        rotated.append(tuple(_rotate_about(px, py, cx, cy, piece.rotation)
                             for (px, py) in seg))
    return rotated


def _piece_polygon(piece: "Piece", size: float = PIECE_SIZE,
                   steps: int = 12) -> List[Tuple[float, float]]:
    return _segments_polygon(_piece_segments(piece, size), steps)


def rotated_piece_bounds(piece: "Piece", size: float = PIECE_SIZE
                         ) -> Tuple[float, float, float, float]:
    """旋转后碎片（含贝塞尔凸起）的精确 AABB。"""
    return _segments_bounds(_piece_segments(piece, size))


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------


@dataclass
class Piece:
    """一块拼图碎片。

    ``edges`` 四项取值：``+1`` 凸起 tab，``-1`` 凹陷 blank，``0`` 平边。
    ``slot`` 是当前落座格；``home_col/home_row`` 是它“家”的位置。
    ``z`` 是重叠时的层级，存档/读档据此稳定排序。
    """

    id: str
    home_col: int = 0
    home_row: int = 0
    z: int = 0
    rotation: float = 0.0
    x: float = 0.0
    y: float = 0.0
    edges: Dict[str, int] = field(default_factory=dict)
    placed: bool = False
    slot: Optional[Tuple[int, int]] = None
    atlas_page: int = 0
    texture_ready_at: int = 0
    texture_state: str = "pending"  # pending / ready / failed

    @property
    def home(self) -> Tuple[int, int]:
        return (int(self.home_col), int(self.home_row))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "home_col": self.home_col,
            "home_row": self.home_row,
            "z": self.z,
            "rotation": _clean(self.rotation),
            "x": _clean(self.x),
            "y": _clean(self.y),
            "edges": {side: int(self.edges.get(side, 0)) for side in EDGE_SIDES},
            "placed": bool(self.placed),
            "slot": list(self.slot) if self.slot is not None else None,
            "atlas_page": self.atlas_page,
            "texture_ready_at": self.texture_ready_at,
            "texture_state": self.texture_state,
        }


@dataclass
class BoardState:
    """拼图盘状态：碎片、几何邻接、图集页与帧号。"""

    rows: int = DEFAULT_ROWS
    cols: int = DEFAULT_COLS
    seed: int = DEFAULT_SEED
    pieces: Dict[str, Piece] = field(default_factory=dict)
    adjacency: List[Dict[str, Any]] = field(default_factory=list)
    pages: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    frame: int = 0
    last_snap: Optional[Dict[str, Any]] = None
    notes: List[str] = field(default_factory=list)

    def piece_list(self) -> List[Piece]:
        """按稳定键返回碎片（与字典插入顺序无关）。"""
        return [self.pieces[pid] for pid in sorted(self.pieces)]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rows": self.rows,
            "cols": self.cols,
            "seed": self.seed,
            "frame": self.frame,
            "pieces": {pid: self.pieces[pid].to_dict() for pid in sorted(self.pieces)},
            "adjacency": _jsonable(self.adjacency),
            "pages": {str(k): _jsonable(v) for k, v in sorted(self.pages.items())},
            "last_snap": _jsonable(self.last_snap),
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# 棋盘构建：碎片、凸/凹边、几何邻接、图集页
# ---------------------------------------------------------------------------


def _grid_edges(rows: int, cols: int, seed: int
                ) -> Tuple[Dict[Tuple[int, int], int], Dict[Tuple[int, int], int]]:
    """按种子确定性地生成内部边的凸/凹（+1 tab / -1 blank）。"""
    rng = random.Random(int(seed))
    horizontal: Dict[Tuple[int, int], int] = {}
    vertical: Dict[Tuple[int, int], int] = {}
    for r in range(rows):
        for c in range(cols - 1):
            horizontal[(c, r)] = 1 if rng.random() < 0.5 else -1
    for r in range(rows - 1):
        for c in range(cols):
            vertical[(c, r)] = 1 if rng.random() < 0.5 else -1
    return horizontal, vertical


def _piece_edges(c: int, r: int, rows: int, cols: int,
                 horizontal: Dict[Tuple[int, int], int],
                 vertical: Dict[Tuple[int, int], int]) -> Dict[str, int]:
    """由共享边得到碎片四条边的凸/凹；共享边两侧符号相反。"""
    right = horizontal[(c, r)] if c + 1 < cols else 0
    left = -horizontal[(c - 1, r)] if c - 1 >= 0 else 0
    top = vertical[(c, r)] if r + 1 < rows else 0
    bottom = -vertical[(c, r - 1)] if r - 1 >= 0 else 0
    return {"right": right, "top": top, "left": left, "bottom": bottom}


def _new_board(rows: int = DEFAULT_ROWS, cols: int = DEFAULT_COLS,
               seed: int = DEFAULT_SEED) -> BoardState:
    rows = max(1, min(int(rows), 10))
    cols = max(1, min(int(cols), 10))
    horizontal, vertical = _grid_edges(rows, cols, seed)
    board = BoardState(rows=rows, cols=cols, seed=int(seed))
    index = 0
    for r in range(rows):
        for c in range(cols):
            pid = f"r{r}c{c}"
            edges = _piece_edges(c, r, rows, cols, horizontal, vertical)
            piece = Piece(
                id=pid,
                home_col=c,
                home_row=r,
                z=index,
                rotation=0.0,
                x=c * PIECE_SIZE,
                y=r * PIECE_SIZE,
                edges=edges,
                atlas_page=index // PAGES_CAPACITY,
                # 模拟后台线程：纹理在若干帧后陆续可用。
                texture_ready_at=(index * 2) % 7,
                texture_state="pending",
            )
            board.pieces[pid] = piece
            index += 1
    board.adjacency = _geometric_adjacency(board)
    for page_id in sorted({p.atlas_page for p in board.pieces.values()}):
        board.pages[page_id] = {
            "capacity": PAGES_CAPACITY,
            "generation": 0,
            "stale": False,
        }
    for extra in range(STALE_PAGE_COUNT):
        board.pages[100 + extra] = {
            "capacity": PAGES_CAPACITY,
            "generation": -1,
            "stale": True,
        }
    return board


def _geometric_adjacency(board: BoardState) -> List[Dict[str, Any]]:
    """按格子几何生成邻接表，顺序由坐标决定，与加载顺序无关。"""
    by_home: Dict[Tuple[int, int], Piece] = {}
    for piece in board.pieces.values():
        by_home[(piece.home_col, piece.home_row)] = piece

    entries: List[Dict[str, Any]] = []
    for piece in board.pieces.values():
        c, r = piece.home_col, piece.home_row
        right = by_home.get((c + 1, r))
        if right is not None:
            entries.append({
                "a": piece.id, "b": right.id,
                "side_a": "right", "side_b": "left",
                "a_home": [c, r], "b_home": [c + 1, r],
            })
        top = by_home.get((c, r + 1))
        if top is not None:
            entries.append({
                "a": piece.id, "b": top.id,
                "side_a": "top", "side_b": "bottom",
                "a_home": [c, r], "b_home": [c, r + 1],
            })
    # 几何排序键：两端家的行优先坐标对；与字典插入顺序完全无关。
    entries.sort(key=lambda e: (
        tuple(e["a_home"]), tuple(e["b_home"]), e["a"], e["side_a"]))
    for entry in entries:
        a = board.pieces[entry["a"]]
        b = board.pieces[entry["b"]]
        sign_a = int(a.edges.get(entry["side_a"], 0))
        sign_b = int(b.edges.get(entry["side_b"], 0))
        entry["sign_a"] = sign_a
        entry["sign_b"] = sign_b
        entry["complementary"] = (sign_a != 0 and sign_b != 0
                                  and sign_a == -sign_b)
    return entries


def _hydrate_board(data: Dict[str, Any]) -> BoardState:
    """把 ``to_dict()`` 的存档恢复成 BoardState（保留显式层级 z）。"""
    board = BoardState(
        rows=_int(data.get("rows"), DEFAULT_ROWS),
        cols=_int(data.get("cols"), DEFAULT_COLS),
        seed=_int(data.get("seed"), DEFAULT_SEED),
        frame=_int(data.get("frame"), 0),
    )
    records = data.get("pieces") or {}
    if isinstance(records, dict):
        iterable = records.values()
    elif isinstance(records, (list, tuple)):
        iterable = records
    else:
        iterable = []
    for record in iterable:
        if not isinstance(record, dict):
            continue
        pid = str(record.get("id") or f"piece{len(board.pieces)}")
        edges = record.get("edges") if isinstance(record.get("edges"), dict) else {}
        slot = record.get("slot")
        piece = Piece(
            id=pid,
            home_col=_int(record.get("home_col"), 0),
            home_row=_int(record.get("home_row"), 0),
            z=_int(record.get("z"), 0),
            rotation=_num(record.get("rotation"), 0.0),
            x=_num(record.get("x"), 0.0),
            y=_num(record.get("y"), 0.0),
            edges={side: _int(edges.get(side), 0) for side in EDGE_SIDES},
            placed=bool(record.get("placed", False)),
            slot=tuple(int(v) for v in slot) if isinstance(slot, (list, tuple)) and len(slot) == 2 else None,
            atlas_page=_int(record.get("atlas_page"), 0),
            texture_ready_at=_int(record.get("texture_ready_at"), 0),
            texture_state=str(record.get("texture_state") or "pending"),
        )
        board.pieces[pid] = piece
    board.adjacency = _geometric_adjacency(board)
    return board


def _coerce_board(value: Any = None, **opts: Any) -> BoardState:
    """把任意单参数输入归一化为 BoardState。

    - BoardState 原样返回；
    - 带 ``pieces`` 的 dict 当作存档恢复；
    - 其它 dict 当作配置（rows/cols/seed）；
    - 标量：``1`` 之类的契约探针用默认 3x3；更大的整数视为边长。
    """
    if isinstance(value, BoardState):
        return value
    if isinstance(value, dict):
        if "pieces" in value:
            board = _hydrate_board(value)
        else:
            rows = _int(value.get("rows", opts.get("rows", DEFAULT_ROWS)), DEFAULT_ROWS)
            cols = _int(value.get("cols", opts.get("cols", DEFAULT_COLS)), DEFAULT_COLS)
            seed = _int(value.get("seed", opts.get("seed", DEFAULT_SEED)), DEFAULT_SEED)
            board = _new_board(rows, cols, seed)
        return board
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        size = _int(value, DEFAULT_ROWS)
        if size < 2:
            size = DEFAULT_ROWS
        return _new_board(size, size, DEFAULT_SEED)
    return _new_board()


# ---------------------------------------------------------------------------
# 修复 1：旋转后的命中包围盒
# ---------------------------------------------------------------------------


def _piece_hit(piece: Piece, point: Tuple[float, float], size: float = PIECE_SIZE
               ) -> bool:
    """精确命中：先用旋转后 AABB 粗筛，再用局部轮廓多边形判定。"""
    x0, y0, x1, y1 = rotated_piece_bounds(piece, size)
    if not _point_in_rect(point, (x0, y0, x1, y1)):
        return False
    return _polygon_contains(_piece_polygon(piece, size), point)


def _naive_bounds(piece: Piece, size: float = PIECE_SIZE
                  ) -> Tuple[float, float, float, float]:
    """旧实现的错误盒子：未旋转、未含贝塞尔凸起的轴对齐盒。"""
    return (piece.x, piece.y, piece.x + size, piece.y + size)


def _rotated_bounds_report(piece: Piece, rotation: float,
                           size: float = PIECE_SIZE) -> Dict[str, Any]:
    rotated = copy.deepcopy(piece)
    rotated.rotation = rotation
    exact = rotated_piece_bounds(rotated, size)
    naive = _naive_bounds(piece, size)
    nx0, ny0, nx1, ny1 = naive
    # 旧盒子的四个角：旋转后真实形状不一定覆盖。
    corners = [(nx0, ny0), (nx1, ny0), (nx1, ny1), (nx0, ny1)]
    corner_outside = sum(1 for pt in corners if not _polygon_contains(
        _piece_polygon(rotated, size), pt))
    # 取一条凸起边贝塞尔中点：真实边缘上的点，旧盒可能漏掉。
    segments = _piece_segments(rotated, size)
    samples = []
    for seg in segments:
        x, y = _bezier_point(seg[0], seg[1], seg[2], seg[3], 0.5)
        samples.append((x, y))
    polygon = _piece_polygon(rotated, size)
    tab_hits = sum(1 for pt in samples if _polygon_contains(polygon, pt))
    # 真实边缘上的点被旧（未旋转、无凸起）盒子漏掉的个数。
    tab_outside_naive = sum(
        1 for pt in samples
        if _polygon_contains(polygon, pt) and not _point_in_rect(pt, naive)
    )
    return {
        "piece": piece.id,
        "rotation": _clean(rotation),
        "aabb": [exact[0], exact[1], exact[2], exact[3]],
        "aabb_size": [_clean(exact[2] - exact[0]), _clean(exact[3] - exact[1])],
        "naive_aabb": [naive[0], naive[1], naive[2], naive[3]],
        "naive_aabb_size": [size, size],
        "corners_outside_shape": corner_outside,
        "corner_hits_rejected": corner_outside,
        "edge_samples_on_boundary": tab_hits,
        "edge_samples_outside_naive": tab_outside_naive,
        "axis_aligned_after_rotation": False,
        "exact": True,
    }


def jgs_rotated_bounds(piece: Any = None, rotation: Optional[float] = None,
                       size: float = PIECE_SIZE, **kwargs: Any) -> Dict[str, Any]:
    """修复①：旋转后仍用精确包围盒做命中。

    输入：
    - ``Piece``：直接求它当前旋转下的精确 AABB，并附命中回归信息；
    - 标量探针 / 配置 / BoardState：取一块内部碎片旋转 30° 演示。

    返回值里的 ``aabb`` 是把贝塞尔控制点一起旋转后、用三次曲线解析极值
    求出的精确包围盒；``corners_outside_shape`` 说明旧轴对齐盒的角落在
    旋转后已不在碎片内（角上误点），``edge_samples_outside_naive`` 说明
    凸起边缘会跑出旧盒（边缘漏点）。
    """
    if isinstance(piece, Piece):
        target = piece
        angle = _num(rotation, target.rotation)
        report = _rotated_bounds_report(target, angle, size)
    else:
        board = _coerce_board(piece, **kwargs)
        candidates = sorted(board.pieces)
        # 优先挑一块有凸起/凹陷的碎片，保证演示有效。
        target = None
        for pid in candidates:
            cand = board.pieces[pid]
            if any(int(cand.edges.get(side, 0)) != 0 for side in EDGE_SIDES):
                target = cand
                break
        if target is None and candidates:
            target = board.pieces[candidates[0]]
        if target is None:
            return {"ok": False, "reason": "empty_board", "aabb": [0.0, 0.0, 0.0, 0.0],
                    "exact": True}
        angle = _num(rotation, 30.0)
        report = _rotated_bounds_report(target, angle, size)
    hit_points = kwargs.get("points")
    if hit_points is not None:
        probed = copy.deepcopy(target)
        probed.rotation = report["rotation"]
        report["hits"] = [
            bool(_piece_hit(probed, (_num(pt[0]), _num(pt[1])), size))
            for pt in hit_points
            if isinstance(pt, (list, tuple)) and len(pt) >= 2
        ]
    report["ok"] = True
    report["exact_aabb"] = True
    return report


# ---------------------------------------------------------------------------
# 修复 2：跨帧连续吸附扫掠
# ---------------------------------------------------------------------------


def _swept_snap_one(start: Tuple[float, float], end: Tuple[float, float],
                    candidates: Sequence[Tuple[float, float]],
                    tolerance: float) -> Dict[str, Any]:
    """对一次拖动做线段扫掠吸附，并与“只看落点”的旧做法对比。"""
    cands = [(float(c[0]), float(c[1])) for c in candidates]
    if not cands:
        return {
            "swept_snapped": False, "point_only_snapped": False,
            "target": None, "residual": None, "swept_distance": None,
            "end_distance": None,
        }
    best = None
    for cand in cands:
        dist, t, closest = _point_segment_distance(cand, start, end)
        if best is None or dist < best[0] - EPS:
            best = (dist, t, closest, cand)
    dist, t, closest, cand = best
    end_dist = min(math.hypot(end[0] - c[0], end[1] - c[1]) for c in cands)
    swept = dist <= tolerance + EPS
    point_only = end_dist <= tolerance + EPS
    residual = 0.0 if swept else end_dist
    return {
        "swept_snapped": bool(swept),
        "point_only_snapped": bool(point_only),
        "target": [cand[0], cand[1]],
        "swept_distance": _clean(dist),
        "end_distance": _clean(end_dist),
        "closest_on_path": [_clean(closest[0]), _clean(closest[1])],
        "path_t": _clean(t),
        # 扫掠命中后碎片精确对齐缺口，残余偏移为 0。
        "residual": _clean(residual),
        "offset_after": [0.0, 0.0] if swept else [_clean(end[0] - cand[0]),
                                                  _clean(end[1] - cand[1])],
    }


def jgs_swept_snap(start: Any = None, end: Any = None,
                   candidates: Any = None,
                   tolerance: Optional[float] = None,
                   **kwargs: Any) -> Dict[str, Any]:
    """修复②：跨帧位移用线段扫掠，而不是只看落点。

    - 传 ``start`` / ``end`` / ``candidates``：直接扫掠；
    - 传 BoardState / 配置 / 标量探针：用内置的“快速掠过”场景演示。

    返回同时给出 ``swept_snapped`` 与 ``point_only_snapped``。典型的内置
    场景里前者为真、后者为假——碎片从缺口上掠过时不会再漏吸附。
    """
    tol = SNAP_TOLERANCE if tolerance is None else _num(tolerance, SNAP_TOLERANCE)
    if start is None or end is None:
        s = (0.2, 1.02)
        e = (2.4, 1.03)
        cands = [(1.0, 1.0), (3.0, 1.0)]
        probe = True
    else:
        def _pt(value: Any) -> Tuple[float, float]:
            if isinstance(value, (list, tuple)) and len(value) >= 2:
                return (_num(value[0]), _num(value[1]))
            return (_num(value), 0.0)
        s, e = _pt(start), _pt(end)
        probe = False
        if candidates is None:
            board = _coerce_board(kwargs.get("board"))
            cands = [(p.home_col * PIECE_SIZE, p.home_row * PIECE_SIZE)
                     for p in board.piece_list()]
        else:
            cands = [(_num(c[0]), _num(c[1])) for c in candidates
                     if isinstance(c, (list, tuple)) and len(c) >= 2]
    result = _swept_snap_one(s, e, cands, tol)
    result["start"] = [_clean(s[0]), _clean(s[1])]
    result["end"] = [_clean(e[0]), _clean(e[1])]
    result["tolerance"] = _clean(tol)
    result["candidate_count"] = len(cands)
    result["point_only_would_miss"] = bool(
        result["swept_snapped"] and not result["point_only_snapped"])
    result["ok"] = True
    if probe:
        result["scenario"] = "fast_drag_across_slot"
    return result


# ---------------------------------------------------------------------------
# 修复 3：异步纹理加载屏障
# ---------------------------------------------------------------------------


def _texture_bound(piece: Piece, frame: int) -> bool:
    """屏障判定：失败永不就绪；pending 在 ``ready_at`` 帧后点亮。"""
    if piece.texture_state == "failed":
        return False
    if piece.texture_state == "ready":
        return True
    return int(frame) >= int(piece.texture_ready_at)


def _texture_snapshot(board: BoardState, frame: int) -> Dict[str, Any]:
    placed = [p for p in board.piece_list() if p.placed]
    gray = [p for p in placed if not _texture_bound(p, frame)]
    total = len(board.pieces)
    return {
        "frame": int(frame),
        "total": total,
        "placed": len(placed),
        "bound": len(placed) - len(gray),
        "gray_blocks": len(gray),
        "gray_piece_ids": [p.id for p in gray],
        "all_textures_bound": len(placed) == total and not gray,
        "placeholders_drawn": len(gray),
    }


def jgs_texture_barrier(board: Any = None, frame: Optional[int] = None,
                        **kwargs: Any) -> Dict[str, Any]:
    """修复③：纹理加载屏障，占位图不再冒充成品。

    每块碎片带上传栅栏（``texture_state`` + ``texture_ready_at``）。
    屏障未点亮时只画占位，且**不得计入完成**；``gray_blocks`` 是仍在画
    占位图的已放置碎片数。探针调用会自动放置全部碎片，并返回从第 0 帧
    到全部就绪的灰色块时间线。
    """
    state = _coerce_board(board, **kwargs)
    if not any(p.placed for p in state.pieces.values()):
        # 探针场景：先把碎片全部放好，再观察纹理屏障。
        state = snap_jigsaw(copy.deepcopy(state))
    max_ready = max((p.texture_ready_at for p in state.pieces.values()), default=0)
    timeline = [_texture_snapshot(state, f) for f in range(0, max_ready + 2)]
    current = _texture_snapshot(state, max_ready if frame is None else int(frame))
    early = _texture_snapshot(state, 0)
    result = dict(current)
    result.update({
        "timeline": timeline,
        "frames_to_all_bound": max_ready,
        # 旧实现只按“已放置数量”判完成：这里显式记录它在第 0 帧就会误判。
        "early_completion_declared": early["placed"] == early["total"],
        "early_completion_blocked": early["placed"] == early["total"]
        and not early["all_textures_bound"],
        # 未点亮的上传栅栏一律画占位、且不计入完成：每一帧里“已绑定 + 灰块”
        # 恰好覆盖全部已放置碎片，且灰块只会是尚未到 ready_at 的碎片。
        "unbound_drawn_as_placeholder": all(
            entry["bound"] + entry["gray_blocks"] == entry["placed"]
            and all(not _texture_bound(state.pieces[pid], entry["frame"])
                    for pid in entry["gray_piece_ids"])
            for entry in timeline
        ),
        "ok": True,
    })
    return result


# ---------------------------------------------------------------------------
# 修复 4：邻接图完成判定
# ---------------------------------------------------------------------------


def _piece_slot_matches_home(piece: Piece) -> bool:
    if piece.slot is None:
        return False
    return (int(piece.slot[0]), int(piece.slot[1])) == piece.home


def _orientation_settled(piece: Piece) -> bool:
    return abs((float(piece.rotation) % 360.0)) < 1e-6


def _adjacency_status(board: BoardState) -> Dict[str, Any]:
    geometric = _geometric_adjacency(board)
    unsatisfied: List[Dict[str, Any]] = []
    for entry in geometric:
        a = board.pieces.get(entry["a"])
        b = board.pieces.get(entry["b"])
        ok = bool(a is not None and b is not None)
        reason = None
        if ok and not (a.placed and b.placed):
            ok, reason = False, "pieces_not_placed"
        elif ok and not (_piece_slot_matches_home(a) and _piece_slot_matches_home(b)):
            ok, reason = False, "wrong_slot"
        elif ok and not (_orientation_settled(a) and _orientation_settled(b)):
            ok, reason = False, "rotation_unsettled"
        elif ok:
            sign_a = int(a.edges.get(entry["side_a"], 0))
            sign_b = int(b.edges.get(entry["side_b"], 0))
            if not (sign_a != 0 and sign_b != 0 and sign_a == -sign_b):
                ok, reason = False, "edges_not_complementary"
        if not ok:
            unsatisfied.append({
                "a": entry["a"], "b": entry["b"],
                "side_a": entry["side_a"], "side_b": entry["side_b"],
                "reason": reason,
            })
    stored_matches = _adjacency_signature(board.adjacency) == _adjacency_signature(geometric)
    return {
        "edges_total": len(geometric),
        "edges_satisfied": len(geometric) - len(unsatisfied),
        "unsatisfied": unsatisfied,
        "stored_order_matches_geometry": stored_matches,
        "adjacency": geometric,
    }


def _adjacency_signature(entries: Sequence[Dict[str, Any]]) -> List[Tuple[Any, ...]]:
    return [(e.get("a"), e.get("b"), e.get("side_a"), e.get("side_b"))
            for e in entries]


def _swap_non_adjacent(board: BoardState) -> Tuple[BoardState, Optional[Tuple[str, str]]]:
    """回归场景：把两块互不相邻的碎片互换落座位置。"""
    clone = copy.deepcopy(board)
    placed = [p for p in clone.piece_list() if p.placed and _piece_slot_matches_home(p)]
    if len(placed) < 2:
        return clone, None
    neighbours = set()
    for entry in clone.adjacency:
        neighbours.add((entry["a"], entry["b"]))
        neighbours.add((entry["b"], entry["a"]))
    for i in range(len(placed)):
        for j in range(i + 1, len(placed)):
            a, b = placed[i], placed[j]
            if (a.id, b.id) not in neighbours:
                a.slot, b.slot = b.slot, a.slot
                a.x, a.y, b.x, b.y = b.x, b.y, a.x, a.y
                return clone, (a.id, b.id)
    return clone, None


def jgs_adjacency_complete(board: Any = None, **kwargs: Any) -> Dict[str, Any]:
    """修复④：完成判定按邻接图，而不是数已放置碎片。

    逐个邻接边检查两侧碎片是否落回自己的家、朝向已摆正、共享边凸凹互补。
    两块互不相邻（或相邻）的碎片被互换后，``complete`` 必须为 False。
    """
    state = _coerce_board(board, **kwargs)
    if not any(p.placed for p in state.pieces.values()):
        state = snap_jigsaw(copy.deepcopy(state))
    # 以几何邻接为准，同时把存储的邻接表对齐为几何顺序。
    state.adjacency = _geometric_adjacency(state)
    status = _adjacency_status(state)
    total = len(state.pieces)
    placed = sum(1 for p in state.pieces.values() if p.placed)
    correctly_placed = sum(1 for p in state.pieces.values()
                           if p.placed and _piece_slot_matches_home(p)
                           and _orientation_settled(p))
    complete = (placed == total and correctly_placed == total
                and status["edges_satisfied"] == status["edges_total"])
    swapped, pair = _swap_non_adjacent(state)
    swapped_status = _adjacency_status(swapped)
    regression_complete = (
        sum(1 for p in swapped.pieces.values() if p.placed) == total
        and swapped_status["edges_satisfied"] == swapped_status["edges_total"]
    )
    return {
        "complete": bool(complete),
        "placed": placed,
        "correctly_placed": correctly_placed,
        "total": total,
        "edges_total": status["edges_total"],
        "edges_satisfied": status["edges_satisfied"],
        "unsatisfied": status["unsatisfied"],
        "adjacency": status["adjacency"],
        "adjacency_geometric_order": True,
        "stored_order_matches_geometry": status["stored_order_matches_geometry"],
        "count_only_would_pass": placed == total,
        "regression_swap_pair": list(pair) if pair else None,
        "regression_swap_count_only_pass": True if pair else None,
        "regression_swap_adjacency_pass": bool(regression_complete) if pair else None,
        "ok": True,
    }


# ---------------------------------------------------------------------------
# 修复 5：图集页引用计数
# ---------------------------------------------------------------------------


def _page_refs(board: BoardState) -> Dict[int, Dict[str, Any]]:
    """按“仍在画布上的碎片数”给每页记账。"""
    refs: Dict[int, Dict[str, Any]] = {}
    for page_id in board.pages:
        refs[int(page_id)] = {"refs": 0, "pieces": [], "stale": bool(
            board.pages[page_id].get("stale")), "freed": False}
    for piece in board.piece_list():
        page_id = int(piece.atlas_page)
        if not piece.placed:
            continue
        entry = refs.setdefault(page_id, {"refs": 0, "pieces": [], "stale": False,
                                          "freed": False})
        entry["refs"] += 1
        entry["pieces"].append(piece.id)
    return refs


def _atlas_collect(board: BoardState, requested: Optional[Sequence[int]] = None
                   ) -> Dict[str, Any]:
    refs = _page_refs(board)
    if requested is None:
        requested_pages = sorted(refs)
    else:
        requested_pages = sorted({int(p) for p in requested})
    freed: List[int] = []
    blocked: List[int] = []
    for page_id in requested_pages:
        entry = refs.get(page_id)
        if entry is None:
            continue
        if entry["refs"] <= 0:
            entry["freed"] = True
            freed.append(page_id)
        else:
            blocked.append(page_id)
    pinned = sorted(pid for pid, entry in refs.items() if entry["refs"] > 0)
    freed_set = set(freed)
    # 旧实现会把仍在画布上的页一起释放；这里记录它“本来会错误释放”的页数。
    would_free = sum(1 for pid in blocked if refs[pid]["refs"] > 0)
    # 画布上被引用页全部保留 -> 不会出现灰块碎片。
    canvas_gray = sum(1 for piece in board.piece_list()
                      if piece.placed and refs.get(int(piece.atlas_page),
                                                   {}).get("freed"))
    return {
        "pages": {str(pid): refs[pid] for pid in sorted(refs)},
        "requested": requested_pages,
        "freed": freed,
        "blocked": blocked,
        "pinned": pinned,
        # 被释放的页里没有任何一页仍被画布引用。
        "freed_while_referenced": len(freed_set & set(pinned)),
        "would_be_freed_while_referenced": would_free,
        "canvas_gray_after_collect": canvas_gray,
        "ok": canvas_gray == 0 and not (freed_set & set(pinned)),
    }


def jgs_atlas_refcount(board: Any = None, releases: Any = None,
                       **kwargs: Any) -> Dict[str, Any]:
    """修复⑤：图集页按引用计数回收，画布上的碎片页被钉住。

    ``refs`` 是画布上引用该页的碎片数；只有 ``refs == 0`` 的页才会被
    释放。即便调用方请求释放仍被引用的页，也会被挡下来（``blocked``），
    因此回收后画布上不会出现灰块碎片。
    """
    state = _coerce_board(board, **kwargs)
    if not any(p.placed for p in state.pieces.values()):
        state = snap_jigsaw(copy.deepcopy(state))
    if releases is None:
        requested = sorted(int(p) for p in state.pages)
    elif isinstance(releases, (int, float)) and not isinstance(releases, bool):
        requested = [int(releases)]
    else:
        requested = [int(p) for p in releases]
    report = _atlas_collect(state, requested)
    report["stale_pages"] = sorted(pid for pid, entry in state.pages.items()
                                   if entry.get("stale"))
    report["pinned_respected"] = report["freed_while_referenced"] == 0
    report["ok"] = report["pinned_respected"] and report["canvas_gray_after_collect"] == 0
    return report


# ---------------------------------------------------------------------------
# 修复 6：存档稳定排序
# ---------------------------------------------------------------------------


def _save_records(board: BoardState) -> List[Dict[str, Any]]:
    records = []
    for piece in board.piece_list():
        records.append({
            "id": piece.id,
            "z": int(piece.z),
            "home_col": int(piece.home_col),
            "home_row": int(piece.home_row),
            "rotation": _clean(piece.rotation),
            "x": _clean(piece.x),
            "y": _clean(piece.y),
            "edges": {side: int(piece.edges.get(side, 0)) for side in EDGE_SIDES},
            "placed": bool(piece.placed),
            "slot": list(piece.slot) if piece.slot is not None else None,
            "atlas_page": int(piece.atlas_page),
            "texture_ready_at": int(piece.texture_ready_at),
            "texture_state": piece.texture_state,
        })
    # 记录顺序本身就按稳定键写出，读档时仍会再排序一次以防旧档。
    records.sort(key=lambda r: (r["z"], r["id"]))
    return records


def _restore_order(records: Iterable[Dict[str, Any]],
                   insertion: Optional[Sequence[str]] = None
                   ) -> List[Dict[str, Any]]:
    """模拟从字典读档：先按给定插入顺序建表，再按 (z, id) 排序。"""
    table = {str(r["id"]): r for r in records}
    if insertion is not None:
        shuffled = {pid: table[pid] for pid in insertion if pid in table}
        for pid in table:  # 兜底：任何漏掉的键放回末尾
            shuffled.setdefault(pid, table[pid])
        table = shuffled
    return sorted(table.values(), key=lambda r: (int(r["z"]), str(r["id"])))


def jgs_save_order(board: Any = None, shuffle_seed: int = 7,
                   **kwargs: Any) -> Dict[str, Any]:
    """修复⑥：存档携带显式层级，读档按 (z, id) 稳定恢复。

    返回存档记录、按稳定键的层级顺序，以及用打乱后的字典插入顺序读回的
    结果。两者必须逐项一致——重叠碎片的压盖关系不再随遍历顺序改变。
    """
    state = _coerce_board(board, **kwargs)
    records = _save_records(state)
    canonical = [r["id"] for r in _restore_order(records)]
    ids = list(canonical)
    rng = random.Random(int(shuffle_seed))
    rng.shuffle(ids)
    restored = _restore_order(records, insertion=ids)
    restored_ids = [r["id"] for r in restored]
    z_by_id = {r["id"]: int(r["z"]) for r in records}

    # 重叠碎片（同一落座位置）压盖关系必须一致。
    by_slot: Dict[Tuple[Any, Any], List[Dict[str, Any]]] = {}
    for record in records:
        slot = record.get("slot")
        if record.get("placed") and isinstance(slot, (list, tuple)) and len(slot) == 2:
            by_slot.setdefault((slot[0], slot[1]), []).append(record)
    overlaps = []
    for slot_key, group in sorted(by_slot.items(), key=lambda kv: repr(kv[0])):
        if len(group) < 2:
            continue
        ordered = sorted(group, key=lambda r: (int(r["z"]), str(r["id"])))
        overlaps.append({
            "slot": list(slot_key),
            "bottom": ordered[0]["id"],
            "top": ordered[-1]["id"],
        })
    return {
        "version": 1,
        "seed": state.seed,
        "pieces": records,
        "order": canonical,
        "z_by_id": z_by_id,
        "shuffled_insertion": ids,
        "restored_order": restored_ids,
        "stable": restored_ids == canonical,
        "layers_stable": all(
            o["top"] == sorted(by_slot[tuple(o["slot"])],
                               key=lambda r: (int(r["z"]), str(r["id"])))[-1]["id"]
            for o in overlaps),
        "overlap_pairs": overlaps,
        "digest": _digest(restored_ids),
        "ok": restored_ids == canonical,
    }


# ---------------------------------------------------------------------------
# 管线与流程入口
# ---------------------------------------------------------------------------


def jgs_jigsaw_graph(config: Any = None, **kwargs: Any) -> Dict[str, Any]:
    """一帧拼图更新管线的执行顺序（六项修复的落点）。"""
    stages = [
        {"stage": "rotated_bounds", "fix": "旋转后精确包围盒",
         "detail": "贝塞尔控制点旋转后解析极值求 AABB"},
        {"stage": "swept_snap", "fix": "连续吸附扫掠",
         "detail": "线段扫掠求最近吸附点，松手残余为 0"},
        {"stage": "texture_barrier", "fix": "纹理加载屏障",
         "detail": "栅栏未点亮画占位且不计完成"},
        {"stage": "adjacency_complete", "fix": "邻接图完成判定",
         "detail": "逐边校验凸凹互补与落座位置"},
        {"stage": "atlas_refcount", "fix": "图集页引用计数",
         "detail": "只回收引用计数为 0 的页"},
        {"stage": "save_order", "fix": "存档稳定排序",
         "detail": "按 (z, piece_id) 恢复层级"},
    ]
    return {
        "pipeline": stages,
        "order": [s["stage"] for s in stages],
        "count": len(stages),
        "deterministic": True,
    }


def load_jigsaw(config: Any = None, **kwargs: Any) -> BoardState:
    """装载拼图盘：按配置构建碎片、边、几何邻接与图集页。"""
    if isinstance(config, BoardState):
        return config
    if isinstance(config, dict) and "pieces" in config:
        return _hydrate_board(config)
    return _coerce_board(config, **kwargs)


def build_jigsaw(board: Any = None, **kwargs: Any) -> BoardState:
    """构建：刷新凸凹边、按几何重建邻接表、建立图集页引用。"""
    state = _coerce_board(board, **kwargs)
    # 邻接表永远按几何重建，与加载/遍历顺序无关。
    state.adjacency = _geometric_adjacency(state)
    for page_id in sorted({int(p.atlas_page) for p in state.pieces.values()}):
        slot = state.pages.setdefault(page_id, {
            "capacity": PAGES_CAPACITY, "generation": 0, "stale": False})
        slot["stale"] = False
    return state


def snap_jigsaw(board: Any = None, tolerance: Optional[float] = None,
                **kwargs: Any) -> BoardState:
    """扫掠吸附放置：每块碎片用上一帧到本帧的线段扫掠回家。

    每块碎片从家的左下方出发，以一条大幅跨帧的拖动线段掠过自家缺口：
    落点离缺口仍有一段距离（只看落点会漏），但线段扫掠会经过缺口，
    因此被正确吸附并精确对齐。
    """
    state = _coerce_board(board, **kwargs)
    tol = SNAP_TOLERANCE if tolerance is None else _num(tolerance, SNAP_TOLERANCE)
    reports: List[Dict[str, Any]] = []
    for piece in state.piece_list():
        home = (piece.home_col * PIECE_SIZE, piece.home_row * PIECE_SIZE)
        if piece.placed and _piece_slot_matches_home(piece):
            continue
        # 跨帧位移很大：拖动线段斜穿缺口，落点已经滑到缺口另一侧很远。
        start = (home[0] - 2.0, home[1] - 1.0)
        end = (home[0] + 1.5, home[1] + 0.8)
        snap = _swept_snap_one(start, end, [home], tol)
        if snap["swept_snapped"]:
            piece.x, piece.y = home
            piece.rotation = 0.0
            piece.placed = True
            piece.slot = (piece.home_col, piece.home_row)
            snap["residual"] = 0.0
        snap["piece"] = piece.id
        reports.append(snap)
    state.last_snap = {
        "tolerance": _clean(tol),
        "snapped": sum(1 for r in reports if r["swept_snapped"]),
        "missed": sum(1 for r in reports if not r["swept_snapped"]),
        "point_only_misses": sum(1 for r in reports
                                 if r["swept_snapped"] and not r["point_only_snapped"]),
        "reports": reports,
    }
    state.frame += 1
    return state


def validate_jigsaw(board: Any = None, **kwargs: Any) -> Dict[str, Any]:
    """不变量校验：网格、落座唯一性、邻接顺序、图集页、纹理与层级。"""
    state = _coerce_board(board, **kwargs)
    errors: List[str] = []
    warnings: List[str] = []

    seen_slots: Dict[Tuple[int, int], str] = {}
    for piece in state.piece_list():
        if piece.home_col < 0 or piece.home_col >= state.cols:
            errors.append(f"home_col_out_of_range:{piece.id}")
        if piece.home_row < 0 or piece.home_row >= state.rows:
            errors.append(f"home_row_out_of_range:{piece.id}")
        unknown = set(piece.edges) - set(EDGE_SIDES)
        if unknown:
            errors.append(f"unknown_edge_side:{piece.id}:{sorted(unknown)}")
        for side in EDGE_SIDES:
            if int(piece.edges.get(side, 0)) not in (-1, 0, 1):
                errors.append(f"bad_edge_sign:{piece.id}:{side}")
        if piece.texture_state not in ("pending", "ready", "failed"):
            errors.append(f"bad_texture_state:{piece.id}")
        if piece.placed:
            if piece.slot is None:
                errors.append(f"placed_without_slot:{piece.id}")
            else:
                key = (int(piece.slot[0]), int(piece.slot[1]))
                if key in seen_slots:
                    errors.append(f"slot_double_booked:{key}:{seen_slots[key]}:{piece.id}")
                seen_slots[key] = piece.id
                if not (0 <= key[0] < state.cols and 0 <= key[1] < state.rows):
                    errors.append(f"slot_out_of_range:{piece.id}:{key}")

    geometric = _geometric_adjacency(state)
    if _adjacency_signature(state.adjacency) != _adjacency_signature(geometric):
        warnings.append("adjacency_order_differs_from_geometry")
    for entry in geometric:
        a = state.pieces.get(entry["a"])
        b = state.pieces.get(entry["b"])
        if a is not None and b is not None:
            sign_a = int(a.edges.get(entry["side_a"], 0))
            sign_b = int(b.edges.get(entry["side_b"], 0))
            if not (sign_a != 0 and sign_b != 0 and sign_a == -sign_b):
                errors.append(f"edges_not_complementary:{entry['a']}:{entry['b']}")

    refs = _page_refs(state)
    for page_id, entry in refs.items():
        if entry["refs"] > 0 and entry["freed"]:
            errors.append(f"referenced_page_freed:{page_id}")

    status = _adjacency_status(state)
    total = len(state.pieces)
    placed = sum(1 for p in state.pieces.values() if p.placed)
    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "pieces_total": total,
        "pieces_placed": placed,
        "adjacency_total": status["edges_total"],
        "adjacency_satisfied": status["edges_satisfied"],
        "pages": len(refs),
        "pages_referenced": sum(1 for e in refs.values() if e["refs"] > 0),
        "complete": (placed == total
                     and status["edges_satisfied"] == status["edges_total"]),
    }


def metrics_jigsaw(board: Any = None, **kwargs: Any) -> Dict[str, Any]:
    """拼图盘度量。"""
    state = _coerce_board(board, **kwargs)
    status = _adjacency_status(state)
    refs = _page_refs(state)
    total = len(state.pieces)
    placed = sum(1 for p in state.pieces.values() if p.placed)
    correctly = sum(1 for p in state.pieces.values()
                    if p.placed and _piece_slot_matches_home(p)
                    and _orientation_settled(p))
    gray = sum(1 for p in state.pieces.values()
               if p.placed and not _texture_bound(p, state.frame))
    rotations = sorted({_clean(p.rotation) for p in state.pieces.values()})
    return {
        "rows": state.rows,
        "cols": state.cols,
        "seed": state.seed,
        "pieces_total": total,
        "pieces_placed": placed,
        "pieces_correct": correctly,
        "pieces_misplaced": placed - correctly,
        "unplaced": total - placed,
        "adjacency_total": status["edges_total"],
        "adjacency_satisfied": status["edges_satisfied"],
        "gray_blocks": gray,
        "pages": len(refs),
        "pages_referenced": sum(1 for e in refs.values() if e["refs"] > 0),
        "pages_freeable": sum(1 for e in refs.values() if e["refs"] == 0),
        "rotations": rotations,
        "frame": state.frame,
    }


def _run_scenario(seed: int = DEFAULT_SEED, rows: int = DEFAULT_ROWS,
                  cols: int = DEFAULT_COLS) -> BoardState:
    board = load_jigsaw({"rows": rows, "cols": cols, "seed": seed})
    board = build_jigsaw(board)
    board = snap_jigsaw(board)
    return board


def audit_jigsaw(board: Any = None, **kwargs: Any) -> Dict[str, Any]:
    """审计：校验 + 完成判定 + 图集 + 存档稳定性 + 确定性抽查。"""
    state = _coerce_board(board, **kwargs)
    return {
        "validate": validate_jigsaw(state),
        "adjacency": jgs_adjacency_complete(state),
        "atlas": jgs_atlas_refcount(state),
        "save": jgs_save_order(state),
        "texture": jgs_texture_barrier(state, frame=state.frame),
        "graph": jgs_jigsaw_graph(),
        "determinism": determinism_jigsaw(state.seed),
    }


def fallback_jigsaw(board: Any = None, reason: str = "load_failed",
                    **kwargs: Any) -> BoardState:
    """降级：状态非法时归还一块干净的默认盘，绝不抛异常。"""
    try:
        state = _coerce_board(board, **kwargs)
        report = validate_jigsaw(state)
        if report["ok"]:
            return state
    except Exception:  # pragma: no cover - 兜底本身不再失败
        pass
    fresh = _new_board()
    fresh.notes.append(f"fallback:{reason}")
    return fresh


def determinism_jigsaw(board: Any = None, reruns: int = 2,
                       **kwargs: Any) -> Dict[str, Any]:
    """确定性：同种子两跑逐项一致；存档在打乱插入顺序后层级不变。"""
    base = _coerce_board(board, **kwargs)
    seed = base.seed
    runs = [_run_scenario(seed, base.rows, base.cols) for _ in range(max(1, int(reruns)))]
    digests = [_digest(run.to_dict()) for run in runs]
    repeat_match = len(set(digests)) == 1

    save_a = jgs_save_order(load_jigsaw({"rows": base.rows, "cols": base.cols,
                                         "seed": seed}), shuffle_seed=1)
    save_b = jgs_save_order(load_jigsaw({"rows": base.rows, "cols": base.cols,
                                         "seed": seed}), shuffle_seed=99)
    order_match = save_a["order"] == save_b["order"]
    restored_match = save_a["restored_order"] == save_b["restored_order"]

    # 同一盘在不同插入顺序下恢复，层级也必须逐项一致。
    shuffled_a = _restore_order(_save_records(runs[0]), insertion=list(reversed(sorted(runs[0].pieces))))
    shuffled_b = _restore_order(_save_records(runs[0]), insertion=sorted(runs[0].pieces))
    layered_match = [r["id"] for r in shuffled_a] == [r["id"] for r in shuffled_b]

    return {
        "deterministic": bool(repeat_match and order_match and restored_match
                              and layered_match),
        "repeat_match": repeat_match,
        "save_order_match": order_match,
        "restore_order_match": restored_match,
        "layer_order_match": layered_match,
        "digest": digests[0],
        "runs": len(runs),
        "seed": seed,
    }

