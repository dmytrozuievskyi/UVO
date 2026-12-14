import math
import gpu
from gpu_extras.batch import batch_for_shader

from .. import utils
from . import intersect
from . import offscreen

self_cache  = {}
cross_cache = {}

batches = {'hatch': None, 'checker': None}
raw     = {'hatch': None, 'checker': None}
classify_valid = False

hatch_seg_cache       = {}
cross_hatch_seg_cache = {}

inter_island_tris = []
inter_gray        = 0.5   # 1/(n+1); 2+ islands -> exceeds threshold -> red fill
inter_threshold   = 0.6


def _island_in_tile0(isle):
    cx = (isle.aabb[0] + isle.aabb[2]) * 0.5
    cy = (isle.aabb[1] + isle.aabb[3]) * 0.5
    return (math.floor(cx) == 0 and math.floor(cy) == 0)


def _build_offscreen_tris(all_islands_flat, global_inter, global_inter_pairs,
                          tile_crossing_flat, tiled):
    """Populate inter_island_tris for the offscreen red-fill pass."""
    global inter_island_tris, inter_gray, inter_threshold

    seen_norm_keys = set()
    inter_tris_raw = []
    n_unique       = 0

    if tiled:
        painted_crossing = set()
        for fi in tile_crossing_flat:
            isle = all_islands_flat[fi]
            mn_u, mn_v, mx_u, mx_v = isle.aabb
            touches_tile0 = (mn_u < 1.0 - intersect.UV_EPS and mx_u > intersect.UV_EPS and
                             mn_v < 1.0 - intersect.UV_EPS and mx_v > intersect.UV_EPS)
            if touches_tile0:
                inter_tris_raw.append(isle.tris)
                inter_tris_raw.append(isle.tris)
                n_unique += 1
                if _island_in_tile0(isle):
                    painted_crossing.add(fi)

        for fi_a, fi_b in global_inter_pairs:
            if fi_a in painted_crossing or fi_b in painted_crossing:
                continue
            isle_a = all_islands_flat[fi_a]
            isle_b = all_islands_flat[fi_b]
            if not _island_in_tile0(isle_a) and not _island_in_tile0(isle_b):
                continue
            norm_a = intersect.normalize_island(isle_a)
            norm_b = intersect.normalize_island(isle_b)
            for norm in (norm_a, norm_b):
                key = norm.uv_key
                if key is not None:
                    if key in seen_norm_keys:
                        continue
                    seen_norm_keys.add(key)
                inter_tris_raw.append(norm.tris)
                n_unique += 1
    else:
        for fi, isle in enumerate(all_islands_flat):
            if fi not in global_inter:
                continue
            if fi in tile_crossing_flat:
                inter_tris_raw.append(isle.tris)
                inter_tris_raw.append(isle.tris)
                n_unique += 1
                continue
            key = isle.uv_key
            if key is not None:
                if key in seen_norm_keys:
                    continue
                seen_norm_keys.add(key)
            inter_tris_raw.append(isle.tris)
            n_unique += 1

    inter_gray        = 1.0 / (n_unique + 1) if n_unique > 0 else 0.5
    inter_threshold   = inter_gray * 1.5
    inter_island_tris = [tri for tris in inter_tris_raw for tri in tris]
    offscreen.mark_dirty()


def rebuild_from_cache(props, obj_cache):
    """Rebuild hatch/checker GPU batches from classify caches (no re-classification)."""
    global classify_valid

    opacity = props.intersect_opacity
    tiled   = (props.intersect_uv_mode == 'TILED')

    all_islands_flat = [
        isle
        for cache in obj_cache.values()
        if cache.get('islands')
        for isle in cache['islands']
    ]

    global_inter       = set()
    global_stack       = set()
    global_inter_pairs = set()

    obj_names    = list(obj_cache.keys())
    base_indices = {}
    idx = 0
    for name, cache in obj_cache.items():
        base_indices[name] = idx
        idx += len(cache.get('islands') or [])

    for name in obj_names:
        entry = self_cache.get(name)
        if not entry:
            continue
        base = base_indices[name]
        for li in entry.get('inter_idx', ()):
            global_inter.add(base + li)
        for li in entry.get('stack_idx', ()):
            global_stack.add(base + li)
        for la, lb in entry.get('inter_pairs') or ():
            fa, fb = base + la, base + lb
            global_inter_pairs.add((fa, fb) if fa < fb else (fb, fa))

    for i in range(len(obj_names)):
        for j in range(i + 1, len(obj_names)):
            na, nb   = utils.make_pair_key(obj_names[i], obj_names[j])
            pair_key = (na, nb)
            entry    = cross_cache.get(pair_key)
            if not entry:
                continue
            base_a, base_b = base_indices[na], base_indices[nb]
            for li in entry.get('inter_a', ()):
                global_inter.add(base_a + li)
            for li in entry.get('inter_b', ()):
                global_inter.add(base_b + li)
            for li in entry.get('stack_a', ()):
                global_stack.add(base_a + li)
            for li in entry.get('stack_b', ()):
                global_stack.add(base_b + li)
            for la, lb in entry.get('inter_pairs') or ():
                fa, fb = base_a + la, base_b + lb
                global_inter_pairs.add((fa, fb) if fa < fb else (fb, fa))

    # Tile-crossing detection
    tile_crossing_flat = set()
    for name, cache in obj_cache.items():
        islands = cache.get('islands') or []
        base    = base_indices[name]
        for li in intersect.find_tile_crossing_islands(islands):
            fi = base + li
            global_inter.add(fi)
            tile_crossing_flat.add(fi)

    hatch_coords, hatch_colors     = [], []
    checker_coords, checker_colors = [], []
    checker_col = (1.0, 1.0, 1.0, opacity)
    _hits = _miss = 0
    live_keys = {isle.uv_key for isle in all_islands_flat if isle.uv_key is not None}

    for fi, isle in enumerate(all_islands_flat):
        key = isle.uv_key
        if fi in global_inter:
            r, g, b, _ = isle.color
            hc = (r, g, b, opacity)
            if key is not None and key in hatch_seg_cache:
                segs = hatch_seg_cache[key]; _hits += 1
            else:
                segs = intersect.generate_hatch(isle.tris)
                if key is not None:
                    hatch_seg_cache[key] = segs
                _miss += 1
            for p1, p2 in segs:
                hatch_coords.extend(((p1[0], p1[1], 0.0), (p2[0], p2[1], 0.0)))
                hatch_colors.extend((hc, hc))
        if fi in global_stack:
            if key is not None and key in cross_hatch_seg_cache:
                cross_segs = cross_hatch_seg_cache[key]; _hits += 1
            else:
                cross_segs = intersect.generate_cross_hatch(isle.tris)
                if key is not None:
                    cross_hatch_seg_cache[key] = cross_segs
                _miss += 1
            for p1, p2 in cross_segs:
                checker_coords.extend(((p1[0], p1[1], 0.0), (p2[0], p2[1], 0.0)))
                checker_colors.extend((checker_col, checker_col))

    for dead in [k for k in hatch_seg_cache if k not in live_keys]:
        del hatch_seg_cache[dead]
    for dead in [k for k in cross_hatch_seg_cache if k not in live_keys]:
        del cross_hatch_seg_cache[dead]

    raw['hatch']   = (hatch_coords, hatch_colors) if hatch_coords else None
    raw['checker'] = (checker_coords, checker_colors) if checker_coords else None
    batches['hatch']   = None
    batches['checker'] = None

    _build_offscreen_tris(all_islands_flat, global_inter, global_inter_pairs,
                          tile_crossing_flat, tiled)
    classify_valid = True
    utils.log("async", f"hatch rebuilt: hatch_segs={len(hatch_coords)//2} "
              f"stack={len(global_stack)} hits={_hits} miss={_miss}")


def apply_worker_results(self_results, cross_results, obj_cache, props):
    """Apply worker classify results to local caches and rebuild batches if active."""
    for name, entry in self_results.items():
        if name in obj_cache:
            self_cache[name] = entry

    for pair_key, entry in cross_results.items():
        cross_cache[pair_key] = entry

    for name in list(self_cache):
        if name not in obj_cache:
            del self_cache[name]

    active_pairs = set()
    names = list(obj_cache.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            active_pairs.add(utils.make_pair_key(names[i], names[j]))
    for pk in list(cross_cache):
        if pk not in active_pairs:
            del cross_cache[pk]

    try:
        if props and props.show_intersect and not props.is_muted:
            rebuild_from_cache(props, obj_cache)
    except Exception:
        pass


def sync_classify(props, obj_cache):
    """Run classify synchronously, then rebuild batches from cache (fallback)."""
    utils.log("async", "sync classify fallback")
    tiled = (props.intersect_uv_mode == 'TILED')

    obj_names = list(obj_cache.keys())
    n_objs    = len(obj_names)

    for name in obj_names:
        cache    = obj_cache[name]
        islands  = cache.get('islands') or []
        cur_hash = cache.get('hash')
        prev     = self_cache.get(name)
        if prev and prev.get('uv_hash') == cur_hash:
            continue

        p           = prev or {}
        det_islands = [intersect.normalize_island(i) for i in islands] if tiled else islands
        inter_idx, stack_idx, uv_kh, i_pairs, island_keys, pair_cache = intersect.classify_islands(
            det_islands,
            prev_inter_idx    = p.get('inter_idx'),
            prev_stack_idx    = p.get('stack_idx'),
            prev_uv_key_hash  = p.get('uv_key_hash'),
            prev_inter_pairs  = p.get('inter_pairs'),
            prev_island_keys  = p.get('island_keys'),
            prev_pair_cache   = p.get('pair_cache'),
        )
        self_cache[name] = {
            'uv_hash': cur_hash, 'inter_idx': inter_idx, 'stack_idx': stack_idx,
            'uv_key_hash': uv_kh, 'inter_pairs': i_pairs,
            'island_keys': island_keys, 'pair_cache': pair_cache,
        }

    active_pairs = set()
    for i in range(n_objs):
        for j in range(i + 1, n_objs):
            na, nb   = utils.make_pair_key(obj_names[i], obj_names[j])
            pair_key = (na, nb)
            active_pairs.add(pair_key)

            ca, cb = obj_cache[na], obj_cache[nb]
            ia, ib = ca.get('islands') or [], cb.get('islands') or []
            ha, hb = ca.get('hash'), cb.get('hash')

            prev = cross_cache.get(pair_key)
            if prev and prev.get('ha') == ha and prev.get('hb') == hb:
                continue

            p      = prev or {}
            det_ia = [intersect.normalize_island(i) for i in ia] if tiled else ia
            det_ib = [intersect.normalize_island(i) for i in ib] if tiled else ib
            r_a, r_b, s_a, s_b, uv_h, i_pairs, keys_a, keys_b, pair_cache = intersect.classify_islands_cross(
                det_ia, det_ib,
                prev_inter_a       = p.get('inter_a'),
                prev_inter_b       = p.get('inter_b'),
                prev_stack_a       = p.get('stack_a'),
                prev_stack_b       = p.get('stack_b'),
                prev_uv_hash       = p.get('uv_hash'),
                prev_inter_pairs   = p.get('inter_pairs'),
                prev_island_keys_a = p.get('island_keys_a'),
                prev_island_keys_b = p.get('island_keys_b'),
                prev_pair_cache    = p.get('pair_cache'),
            )
            cross_cache[pair_key] = {
                'ha': ha, 'hb': hb,
                'inter_a': r_a, 'inter_b': r_b, 'stack_a': s_a, 'stack_b': s_b,
                'uv_hash': uv_h, 'inter_pairs': i_pairs,
                'island_keys_a': keys_a, 'island_keys_b': keys_b,
                'pair_cache': pair_cache,
            }

    for name in list(self_cache):
        if name not in obj_cache:
            del self_cache[name]
    for pk in list(cross_cache):
        if pk not in active_pairs:
            del cross_cache[pk]

    rebuild_from_cache(props, obj_cache)


def rebuild_opacity(props):
    """Swap alpha in cached hatch/checker geometry — no reclassification."""
    opacity = props.intersect_opacity
    for key in ('hatch', 'checker'):
        seg_raw = raw.get(key)
        if seg_raw:
            coords, colors = seg_raw
            raw[key] = (coords, [(r, g, b, opacity) for r, g, b, _ in colors])
        batches[key] = None


def evict_object(name):
    self_cache.pop(name, None)
    for pk in list(cross_cache):
        if name in pk:
            del cross_cache[pk]


def clear_batches():
    global classify_valid
    batches['hatch']   = None
    batches['checker'] = None
    raw['hatch']       = None
    raw['checker']     = None
    classify_valid     = False


def clear_mode_exit():
    global inter_island_tris, classify_valid
    self_cache.clear()
    cross_cache.clear()
    clear_batches()
    inter_island_tris = []
    offscreen.mark_dirty()


def clear_all(reset_constants=False):
    global inter_island_tris, inter_gray, inter_threshold
    clear_mode_exit()
    hatch_seg_cache.clear()
    cross_hatch_seg_cache.clear()
    if reset_constants:
        inter_gray      = 0.5
        inter_threshold = 0.6


def draw(props, shader):
    """Draw hatch/checker lines and offscreen red overlap fill."""
    gpu.state.line_width_set(2.0)

    if batches['hatch'] is None and raw.get('hatch'):
        coords, colors = raw['hatch']
        batches['hatch'] = batch_for_shader(shader, 'LINES', {"pos": coords, "color": colors})
        shader.bind()
    if batches['hatch']:
        batches['hatch'].draw(shader)

    if batches['checker'] is None and raw.get('checker'):
        coords, colors = raw['checker']
        batches['checker'] = batch_for_shader(shader, 'LINES', {"pos": coords, "color": colors})
        shader.bind()
    if batches['checker']:
        batches['checker'].draw(shader)

    if inter_island_tris:
        utils.log("pass4", f"tris={len(inter_island_tris)}")
        if offscreen.check_view_matrix():
            offscreen.mark_dirty()
        offscreen.render(inter_island_tris, shader, inter_gray)
        offscreen.composite(props.intersect_opacity, inter_threshold)
        shader.bind()  # restore after offscreen composite
