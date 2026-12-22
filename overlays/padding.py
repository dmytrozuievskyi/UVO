import math
import bpy
import gpu
from gpu_extras.batch import batch_for_shader
from .. import utils
from . import shaders
from . import intersect

batches = {'ok': None, 'bad': None}


_PREC = 5   # decimal places for endpoint key matching

def _rk(p):
    return (round(p[0], _PREC), round(p[1], _PREC))


def _build_contours(segs):
    """Sort unordered (p1, p2) segments into ordered closed loops."""
    if not segs:
        return []

    adj = {}
    for i, (a, b) in enumerate(segs):
        ra, rb = _rk(a), _rk(b)
        adj.setdefault(ra, []).append((rb, a, b, i))
        adj.setdefault(rb, []).append((ra, b, a, i))

    used   = set()
    result = []

    for start_rk in list(adj):
        avail = [e for e in adj[start_rk] if e[3] not in used]
        if not avail:
            continue

        rk_next, p_start, p_next, si = avail[0]
        used.add(si)
        pts    = [p_start, p_next]
        cur_rk = rk_next

        for _ in range(len(segs)):
            if cur_rk == start_rk:
                break
            nxt = [e for e in adj.get(cur_rk, []) if e[3] not in used]
            if not nxt:
                break
            rk2, _, p_n2, si2 = nxt[0]
            used.add(si2)
            pts.append(p_n2)
            cur_rk = rk2

        # Discard open chains.
        if cur_rk != start_rk:
            continue

        if len(pts) >= 3:
            if _rk(pts[-1]) == _rk(pts[0]):
                pts.pop()
            if len(pts) >= 3:
                result.append(pts)

    return result


_MITER_CAP = 4.0   # clamps miter scale at sharp concave corners


def _in_tri(px, py, t):
    ax, ay = t[0]; bx, by = t[1]; cx, cy = t[2]
    d1 = (px-bx)*(ay-by) - (ax-bx)*(py-by)
    d2 = (px-cx)*(by-cy) - (bx-cx)*(py-cy)
    d3 = (px-ax)*(cy-ay) - (cx-ax)*(py-ay)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


def _point_in_island(px, py, tris):
    for t in tris:
        if _in_tri(px, py, t):
            return True
    return False


def _offset_contour(pts, res_x, res_y, pad_px, island_tris):
    """Compute a closed offset contour in UV space using miter joins."""
    n = len(pts)

    px = [(p[0] * res_x, p[1] * res_y) for p in pts]


    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += px[i][0] * px[j][1] - px[j][0] * px[i][1]
    sign = 1.0 if area > 0.0 else -1.0


    en_x = []
    en_y = []
    edge_lens = []
    for i in range(n):
        j  = (i + 1) % n
        dx = px[j][0] - px[i][0]
        dy = px[j][1] - px[i][1]
        L  = math.sqrt(dx * dx + dy * dy)
        edge_lens.append(L)
        if L < 1e-10:
            en_x.append(0.0)
            en_y.append(0.0)
        else:
            en_x.append( sign * dy / L)
            en_y.append(-sign * dx / L)

    # Verify outward direction across all exterior edges by length-weighted vote.
    weight_keep = 0.0
    weight_flip = 0.0
    edge_state  = [None] * n
    for i in range(n):
        L = edge_lens[i]
        if L < 1e-10:
            continue
        j      = (i + 1) % n
        mx_u   = ((px[i][0] + px[j][0]) * 0.5) / res_x
        my_v   = ((px[i][1] + px[j][1]) * 0.5) / res_y
        step_u = en_x[i] / res_x * 1e-3
        step_v = en_y[i] / res_y * 1e-3
        out_in = _point_in_island(mx_u + step_u, my_v + step_v, island_tris)
        in_in  = _point_in_island(mx_u - step_u, my_v - step_v, island_tris)
        if not out_in and in_in:
            edge_state[i] = 'KEEP'
            weight_keep += L
        elif out_in and not in_in:
            edge_state[i] = 'FLIP'
            weight_flip += L

    flipped = weight_flip > weight_keep
    if flipped:
        en_x = [-v for v in en_x]
        en_y = [-v for v in en_y]

    # Mixed winding (figure-8 / partially folded lobe): flip minority exterior edges outward.
    if weight_keep > 0.0 and weight_flip > 0.0:
        flip_target = 'KEEP' if flipped else 'FLIP'
        for i in range(n):
            if edge_state[i] == flip_target:
                en_x[i] = -en_x[i]
                en_y[i] = -en_y[i]


    vx = []
    vy = []
    for i in range(n):
        p = (i - 1) % n
        sx = en_x[p] + en_x[i]
        sy = en_y[p] + en_y[i]
        SL = math.sqrt(sx * sx + sy * sy)
        if SL < 1e-10:
            vx.append(en_x[i] * pad_px)
            vy.append(en_y[i] * pad_px)
        else:
            mx_ = sx / SL
            my_ = sy / SL
            d   = en_x[p] * mx_ + en_y[p] * my_
            if abs(d) < 1e-6:
                scale = _MITER_CAP * pad_px
            else:
                scale = min(pad_px / d, _MITER_CAP * pad_px)
            vx.append(mx_ * scale)
            vy.append(my_ * scale)

    result = []
    for i in range(n):
        j  = (i + 1) % n
        p1 = ((px[i][0] + vx[i]) / res_x, (px[i][1] + vy[i]) / res_y)
        p2 = ((px[j][0] + vx[j]) / res_x, (px[j][1] + vy[j]) / res_y)
        result.append((p1, p2))
    return result


def _offset_segs(island, res_x, res_y, pad_px):
    segs     = intersect.get_clean_boundary_segs(island)
    contours = _build_contours(segs)
    result   = []
    uv_tris  = intersect.get_uv_tris(island)
    for pts in contours:
        if len(pts) >= 3:
            result.extend(_offset_contour(pts, res_x, res_y, pad_px, uv_tris))
    return result


_EPS = 1e-9


def _expanded_aabb(island, pad_u, pad_v):
    mn_u, mn_v, mx_u, mx_v = island.aabb
    return (mn_u - pad_u, mn_v - pad_v, mx_u + pad_u, mx_v + pad_v)


def _extreme_midpoints(segs):
    """Return up to 4 midpoints (min-u, max-u, min-v, max-v edges) for O(N) containment check."""
    if not segs:
        return ()
    e_min_u = e_max_u = e_min_v = e_max_v = None
    min_u = min_v = float('inf')
    max_u = max_v = float('-inf')
    for a, b in segs:
        mu = (a[0] + b[0]) * 0.5
        mv = (a[1] + b[1]) * 0.5
        if mu < min_u: min_u = mu; e_min_u = (mu, mv)
        if mu > max_u: max_u = mu; e_max_u = (mu, mv)
        if mv < min_v: min_v = mv; e_min_v = (mu, mv)
        if mv > max_v: max_v = mv; e_max_v = (mu, mv)
    return tuple({e_min_u, e_max_u, e_min_v, e_max_v})


def _zones_collide(off_a, off_b):
    for a1, a2 in off_a:
        for b1, b2 in off_b:
            if utils.segments_intersect(a1, a2, b1, b2, _EPS, _EPS):
                return True
    if off_a and off_b:
        for pt in _extreme_midpoints(off_a):
            if intersect._point_in_polygon(pt, off_b):
                return True
        for pt in _extreme_midpoints(off_b):
            if intersect._point_in_polygon(pt, off_a):
                return True
    return False


def _find_bad_islands(islands_data, pad_px, shared_seg_cache=None):
    """Return set of island indices whose padding zones overlap."""
    n     = len(islands_data)


    exp_aabbs = []
    for isle, res_x, res_y in islands_data:
        pad_u = pad_px / res_x
        pad_v = pad_px / res_y
        exp_aabbs.append(_expanded_aabb(isle, pad_u, pad_v))

    if n > 1:
        diags = sorted(
            math.sqrt((b[2]-b[0])**2 + (b[3]-b[1])**2) for b in exp_aabbs
        )
        cell = max(0.05, min(0.5, diags[len(diags)//2] * 2.0))
    else:
        cell = 0.5

    grid = {}
    for i, ab in enumerate(exp_aabbs):
        cx0 = int(math.floor(ab[0] / cell))
        cy0 = int(math.floor(ab[1] / cell))
        cx1 = int(math.floor(ab[2] / cell))
        cy1 = int(math.floor(ab[3] / cell))
        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                grid.setdefault((cx, cy), []).append(i)

    candidates = set()
    for cell_ids in grid.values():
        for a in range(len(cell_ids)):
            for b in range(a + 1, len(cell_ids)):
                ia, ib = cell_ids[a], cell_ids[b]
                pk = (ia, ib) if ia < ib else (ib, ia)
                if pk in candidates:
                    continue
                if utils.aabbs_overlap(exp_aabbs[ia], exp_aabbs[ib]):
                    candidates.add(pk)

    if not candidates:
        return set()


    off_cache = {}

    def _get(i):
        if shared_seg_cache is not None and i in shared_seg_cache:
            return shared_seg_cache[i]
        if i not in off_cache:
            isle, res_x, res_y = islands_data[i]
            off_cache[i] = _offset_segs(isle, res_x, res_y, pad_px)
        return off_cache[i]

    bad = set()
    for ia, ib in candidates:
        isle_a = islands_data[ia][0]
        isle_b = islands_data[ib][0]
        if (intersect._aabb_identical(isle_a.aabb, isle_b.aabb)
                and isle_a.uv_key and isle_b.uv_key
                and isle_a.uv_key == isle_b.uv_key):
            continue
        off_a = _get(ia)
        if not off_a:
            continue
        off_b = _get(ib)
        if not off_b:
            continue
        if _zones_collide(off_a, off_b):
            bad.add(ia)
            bad.add(ib)

    return bad


def _get_display_aspect():
    """Return W/H aspect of the current UV editor background image, or 1.0."""
    try:
        space = bpy.context.space_data
        img   = getattr(space, 'image', None) if space else None
        if img and img.size[0] > 0 and img.size[1] > 0:
            return img.size[0] / img.size[1]
    except AttributeError:
        pass
    return 1.0


_PADDING_OPACITY = 0.85


def rebuild(props, obj_cache):
    """Rebuild green/red padding line batches from current island data."""
    global batches

    if not obj_cache:
        batches['ok']  = None
        batches['bad'] = None
        return

    pad_px  = int(props.padding_px)
    aspect  = _get_display_aspect()

    col_ok  = (0.0, 1.0, 0.0, _PADDING_OPACITY)
    col_bad = (1.0, 0.0, 0.0, _PADDING_OPACITY)

    ok_coords,  ok_colors  = [], []
    bad_coords, bad_colors = [], []

    def _add(segs, col, cv, cl):
        for p1, p2 in segs:
            cv += [(p1[0], p1[1], 0.0), (p2[0], p2[1], 0.0)]
            cl += [col, col]

    all_islands_data = []
    for cache in obj_cache.values():
        islands = cache.get('islands')
        if not islands:
            continue
        tex_w = cache.get('tex_w', 1024)
        tex_h = cache.get('tex_h', 1024)
        for isle in islands:
            all_islands_data.append((isle, tex_w, tex_h))

    disp_segs = {}
    square_textures = True
    for i, (isle, res_x, res_y) in enumerate(all_islands_data):
        disp_res_y = res_y / aspect if aspect > 0 else res_y
        disp_segs[i] = _offset_segs(isle, res_x, disp_res_y, pad_px)
        if abs(aspect - 1.0) > 1e-4:
            square_textures = False

    bad_idx = _find_bad_islands(
        all_islands_data, pad_px,
        shared_seg_cache=disp_segs if square_textures else None
    )

    for i, (isle, res_x, res_y) in enumerate(all_islands_data):
        if i in bad_idx:
            continue
        pad_u = pad_px / res_x
        pad_v = pad_px / res_y
        mn_u, mn_v, mx_u, mx_v = isle.aabb
        if (math.floor(mn_u - pad_u + _EPS) != math.floor(mx_u + pad_u - _EPS) or
            math.floor(mn_v - pad_v + _EPS) != math.floor(mx_v + pad_v - _EPS)):
            bad_idx.add(i)

    for i, (isle, res_x, res_y) in enumerate(all_islands_data):
        segs = disp_segs[i]
        if i in bad_idx:
            _add(segs, col_bad, bad_coords, bad_colors)
        else:
            _add(segs, col_ok,  ok_coords,  ok_colors)

    if all_islands_data:
        _, last_res_x, last_res_y = all_islands_data[-1]
    else:
        last_res_x, last_res_y = 1024, 1024

    utils.log("padding", (
        f"pad={pad_px}px res_last={last_res_x}x{last_res_y} aspect={aspect:.3f} "
        f"ok_segs={len(ok_coords)//2} bad_segs={len(bad_coords)//2}"
    ))

    try:
        shader = shaders.get_polyline_smooth_color() or shaders.get_smooth_color()

        def _make(coords, colors):
            if not coords:
                return None
            return batch_for_shader(shader, 'LINES', {"pos": coords, "color": colors})

        batches['ok']  = _make(ok_coords,  ok_colors)
        batches['bad'] = _make(bad_coords, bad_colors)

    except Exception as e:
        utils.log("padding", f"batch build error: {e}")
        batches['ok']  = None
        batches['bad'] = None


def draw(context=None):
    """Draw green/red padding contour lines using DPI-aware polyline width."""
    if not batches['ok'] and not batches['bad']:
        return
    sh = shaders.bind_polyline(context or bpy.context, 1.0)
    if sh is None:
        return
    if batches['ok']:
        batches['ok'].draw(sh)
    if batches['bad']:
        batches['bad'].draw(sh)


def clear():
    """Release GPU batches."""
    batches['ok']  = None
    batches['bad'] = None