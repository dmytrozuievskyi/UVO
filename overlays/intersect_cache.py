import math
import bpy
import gpu
from gpu_extras.batch import batch_for_shader

from .. import utils
from . import intersect
from . import offscreen
from . import shaders

self_cache  = {}
cross_cache = {}

batches = {'hatch': None, 'checker': None, 'outline': None}
raw     = {'hatch': None, 'checker': None, 'outline': None}
classify_valid = False

hatch_seg_cache       = {}
cross_hatch_seg_cache = {}

inter_island_tris   = []
self_overlap_groups = []

_CROSS_HATCH_ALPHA_MULT = 0.65
_OUTLINE_ALPHA_MULT     = 0.65


def _island_in_tile0(isle):
    cx = (isle.aabb[0] + isle.aabb[2]) * 0.5
    cy = (isle.aabb[1] + isle.aabb[3]) * 0.5
    return (math.floor(cx) == 0 and math.floor(cy) == 0)


def _translate_tris(tris, du, dv):
    if du == 0 and dv == 0:
        return tris
    return [tuple((u - du, v - dv) for u, v in tri) for tri in tris]


def _group_non_overlapping_tris(entries):
    """Partition [(tris, aabb), ...] into groups whose AABBs do not overlap."""
    groups = []
    group_aabbs = []
    for tris, aabb in entries:
        placed = False
        for gi, g_aabbs in enumerate(group_aabbs):
            if not any(utils.aabbs_overlap(aabb, oa, intersect.EPSILON) for oa in g_aabbs):
                groups[gi].extend(tris)
                g_aabbs.append(aabb)
                placed = True
                break
        if not placed:
            groups.append(list(tris))
            group_aabbs.append([aabb])
    return groups


def _build_offscreen_tris(all_islands_flat, global_inter, global_inter_pairs,
                          tile_crossing_flat, tiled,
                          global_self_fold=None, fold_single_map=None,
                          global_self_partial=None):
    """Populate inter_island_tris (red) and self_overlap_groups (blue) for offscreen fill."""
    global inter_island_tris, self_overlap_groups

    global_self_fold    = global_self_fold or ()
    fold_single_map     = fold_single_map or {}
    global_self_partial = global_self_partial or {}

    seen_norm_keys = set()
    inter_tris_raw = []

    if tiled:
        painted_crossing = set()
        for fi in tile_crossing_flat:
            isle = all_islands_flat[fi]
            mn_u, mn_v, mx_u, mx_v = isle.aabb
            touches_tile0 = (mn_u < 1.0 - intersect.UV_EPS and mx_u > intersect.UV_EPS and
                             mn_v < 1.0 - intersect.UV_EPS and mx_v > intersect.UV_EPS)
            if touches_tile0:
                base_tris = fold_single_map[fi] if fi in global_self_fold else intersect.get_uv_tris(isle)
                inter_tris_raw.append(base_tris)
                inter_tris_raw.append(base_tris)
                if _island_in_tile0(isle):
                    painted_crossing.add(fi)

        for fi_a, fi_b in global_inter_pairs:
            if fi_a in painted_crossing or fi_b in painted_crossing:
                continue
            isle_a = all_islands_flat[fi_a]
            isle_b = all_islands_flat[fi_b]
            if not _island_in_tile0(isle_a) and not _island_in_tile0(isle_b):
                continue
            for fi_x, isle_x in ((fi_a, isle_a), (fi_b, isle_b)):
                norm = intersect.normalize_island(isle_x)
                key = norm.uv_key
                if key is not None:
                    if key in seen_norm_keys:
                        continue
                    seen_norm_keys.add(key)
                if fi_x in global_self_fold:
                    cx = (isle_x.aabb[0] + isle_x.aabb[2]) * 0.5
                    cy = (isle_x.aabb[1] + isle_x.aabb[3]) * 0.5
                    tris_x = _translate_tris(fold_single_map[fi_x], math.floor(cx), math.floor(cy))
                else:
                    tris_x = intersect.get_uv_tris(norm)
                inter_tris_raw.append(tris_x)
    else:
        for fi, isle in enumerate(all_islands_flat):
            if fi not in global_inter:
                continue
            base_tris = fold_single_map[fi] if fi in global_self_fold else intersect.get_uv_tris(isle)
            if fi in tile_crossing_flat:
                inter_tris_raw.append(base_tris)
                inter_tris_raw.append(base_tris)
                continue
            key = isle.uv_key
            if key is not None:
                if key in seen_norm_keys:
                    continue
                seen_norm_keys.add(key)
            inter_tris_raw.append(base_tris)

    inter_island_tris = [tri for tris in inter_tris_raw for tri in tris]

    blue_entries = []
    for fi, tri_indices in global_self_partial.items():
        isle = all_islands_flat[fi]
        uv_tris = intersect.get_uv_tris(isle)
        tris = [uv_tris[ti] for ti in tri_indices if ti < len(uv_tris)]
        if not tris:
            continue
        mn_u = min(v[0] for t in tris for v in t)
        mn_v = min(v[1] for t in tris for v in t)
        mx_u = max(v[0] for t in tris for v in t)
        mx_v = max(v[1] for t in tris for v in t)
        blue_entries.append((tris, (mn_u, mn_v, mx_u, mx_v)))

    self_overlap_groups = _group_non_overlapping_tris(blue_entries)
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

    global_inter        = set()
    global_stack        = set()
    global_inter_pairs  = set()
    global_self_partial = {}
    global_self_fold    = set()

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
        for li, tri_indices in (entry.get('self_partial') or {}).items():
            if tri_indices:
                global_self_partial[base + li] = tri_indices
        for li in entry.get('self_fold') or ():
            global_self_fold.add(base + li)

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

    fold_single_map = {
        fi: intersect.extract_fold_layer_tris(all_islands_flat[fi])
        for fi in global_self_fold
    }

    red_col          = (1.0, 0.0, 0.0, opacity)
    blue_col         = (0.15, 0.50, 1.0, opacity)
    red_outline_col  = (1.0, 0.0, 0.0, opacity * _OUTLINE_ALPHA_MULT)
    blue_outline_col = (0.15, 0.50, 1.0, opacity * _OUTLINE_ALPHA_MULT)
    white_cross_col  = (1.0, 1.0, 1.0, opacity * _CROSS_HATCH_ALPHA_MULT)

    hatch_coords, hatch_colors             = [], []
    checker_coords, checker_colors         = [], []
    red_outline_coords, red_outline_cols   = [], []
    blue_outline_coords, blue_outline_cols = [], []
    stats = [0, 0]  # [hits, miss]
    live_keys = {isle.uv_key for isle in all_islands_flat if isle.uv_key is not None}

    def _append_colored_segs(segs, col, out_coords, out_cols):
        for p1, p2 in segs:
            out_coords.extend(((p1[0], p1[1], 0.0), (p2[0], p2[1], 0.0)))
            out_cols.extend((col, col))

    def _cached_segs(cache_dict, cache_key, builder):
        if cache_key is not None and cache_key in cache_dict:
            stats[0] += 1
            return cache_dict[cache_key]
        segs = builder()
        if cache_key is not None:
            cache_dict[cache_key] = segs
        stats[1] += 1
        return segs

    for fi, isle in enumerate(all_islands_flat):
        key             = isle.uv_key
        is_self_fold    = fi in global_self_fold
        is_self_partial = fi in global_self_partial
        uv_tris         = intersect.get_uv_tris(isle)
        hatch_tris      = fold_single_map[fi] if is_self_fold else uv_tris

        if fi in global_inter:
            h_key = (key, is_self_fold, -45) if key is not None else None
            segs = _cached_segs(
                hatch_seg_cache, h_key,
                lambda: intersect.generate_hatch(hatch_tris, angle_deg=-45),
            )
            _append_colored_segs(segs, red_col, hatch_coords, hatch_colors)

        if is_self_partial:
            s_key = (key, False, 45) if key is not None else None
            segs = _cached_segs(
                hatch_seg_cache, s_key,
                lambda: intersect.generate_hatch(uv_tris, angle_deg=45),
            )
            _append_colored_segs(segs, blue_col, hatch_coords, hatch_colors)

        if is_self_fold or fi in global_stack:
            c_key = (key, is_self_fold) if key is not None else None
            cross_segs = _cached_segs(
                cross_hatch_seg_cache, c_key,
                lambda: intersect.generate_cross_hatch(hatch_tris),
            )
            _append_colored_segs(cross_segs, white_cross_col, checker_coords, checker_colors)
            if is_self_fold:
                b_segs = intersect.get_clean_boundary_segs(isle, fold_single_map[fi])
                _append_colored_segs(b_segs, blue_outline_col, blue_outline_coords, blue_outline_cols)
            else:
                _append_colored_segs(isle.boundary_segs, red_outline_col, red_outline_coords, red_outline_cols)

    outline_coords = red_outline_coords + blue_outline_coords
    outline_colors = red_outline_cols + blue_outline_cols

    for dead in [k for k in hatch_seg_cache if not isinstance(k, tuple) or k[0] not in live_keys]:
        del hatch_seg_cache[dead]
    for dead in [k for k in cross_hatch_seg_cache if not isinstance(k, tuple) or k[0] not in live_keys]:
        del cross_hatch_seg_cache[dead]

    raw['hatch']       = (hatch_coords, hatch_colors) if hatch_coords else None
    raw['checker']     = (checker_coords, checker_colors) if checker_coords else None
    raw['outline']     = (outline_coords, outline_colors) if outline_coords else None
    batches['hatch']   = None
    batches['checker'] = None
    batches['outline'] = None

    _build_offscreen_tris(
        all_islands_flat, global_inter, global_inter_pairs,
        tile_crossing_flat, tiled,
        global_self_fold=global_self_fold,
        fold_single_map=fold_single_map,
        global_self_partial=global_self_partial,
    )
    classify_valid = True
    utils.log("async", f"hatch rebuilt: hatch_segs={len(hatch_coords)//2} "
              f"outline_segs={len(outline_coords)//2} stack={len(global_stack)} "
              f"self_partial={len(global_self_partial)} self_fold={len(global_self_fold)} "
              f"hits={stats[0]} miss={stats[1]}")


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
        self_partial, self_fold, so_cache = intersect.classify_self_overlaps(
            islands,
            prev_cache=p.get('self_overlap_cache'),
        )
        self_cache[name] = {
            'uv_hash': cur_hash, 'inter_idx': inter_idx, 'stack_idx': stack_idx,
            'uv_key_hash': uv_kh, 'inter_pairs': i_pairs,
            'island_keys': island_keys, 'pair_cache': pair_cache,
            'self_partial': self_partial, 'self_fold': self_fold,
            'self_overlap_cache': so_cache,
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
    """Swap alpha in cached hatch/checker/outline geometry — no reclassification."""
    opacity = props.intersect_opacity
    mults = {
        'hatch':   1.0,
        'checker': _CROSS_HATCH_ALPHA_MULT,
        'outline': _OUTLINE_ALPHA_MULT,
    }
    for key in ('hatch', 'checker', 'outline'):
        seg_raw = raw.get(key)
        if seg_raw:
            alpha = opacity * mults[key]
            coords, colors = seg_raw
            raw[key] = (coords, [(r, g, b, alpha) for r, g, b, _ in colors])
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
    batches['outline'] = None
    raw['hatch']       = None
    raw['checker']     = None
    raw['outline']     = None
    classify_valid     = False


def clear_mode_exit():
    global inter_island_tris, self_overlap_groups, classify_valid
    self_cache.clear()
    cross_cache.clear()
    clear_batches()
    inter_island_tris   = []
    self_overlap_groups = []
    offscreen.mark_dirty()


def clear_all():
    clear_mode_exit()
    hatch_seg_cache.clear()
    cross_hatch_seg_cache.clear()


def draw(props, shader):
    """Draw hatch/checker lines, offscreen red/blue fills, and stack perimeter outlines."""
    line_shader = shaders.get_polyline_smooth_color() or shader

    for key in ('hatch', 'checker', 'outline'):
        if batches[key] is None and raw.get(key):
            coords, colors = raw[key]
            batches[key] = batch_for_shader(line_shader, 'LINES', {"pos": coords, "color": colors})

    if batches['hatch']:
        line_sh = shaders.bind_polyline(bpy.context, 2.0)
        if line_sh is not None:
            batches['hatch'].draw(line_sh)

    if batches['checker']:
        line_sh = shaders.bind_polyline(bpy.context, 1.0, scale_dpi=False)
        if line_sh is not None:
            batches['checker'].draw(line_sh)

    if inter_island_tris or self_overlap_groups:
        utils.log("pass4", f"red_tris={len(inter_island_tris)} blue_groups={len(self_overlap_groups)}")
        if offscreen.check_view_matrix():
            offscreen.mark_dirty()
        offscreen.render_and_composite(
            inter_island_tris, self_overlap_groups, shader, props.intersect_opacity
        )

    if batches['outline']:
        line_sh = shaders.bind_polyline(bpy.context, 1.5, scale_dpi=False)
        if line_sh is not None:
            batches['outline'].draw(line_sh)

    shader.bind()  # restore SMOOTH_COLOR for subsequent passes
