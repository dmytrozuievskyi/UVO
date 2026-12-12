import bpy
import bmesh
import gpu
import math
import struct
import time
import numpy
from gpu_extras.batch import batch_for_shader
from bpy.app.handlers import persistent
from . import utils
from . import intersect
from . import offscreen
from . import padding
from . import stretch
import sys

draw_handler   = None
is_calculating = False

# {obj_name: {hash, id_batch, islands, id_coords, id_rgba, tex_w, tex_h, target_texel}}
_obj_cache = {}

_isect_self_cache  = {}
_isect_cross_cache = {}

_intersect_batches = {'hatch': None, 'checker': None}
_intersect_raw = {'hatch': None, 'checker': None}
_classify_valid = False

_hatch_seg_cache       = {}
_cross_hatch_seg_cache = {}

_inter_island_tris = []

_inter_gray      = 0.5   # 1/(n+1); 2+ islands → exceeds threshold → red fill
_inter_threshold = 0.6

_shader = None

# Async job tracking
_classify_job_id   = 0
_stretch_job_id    = 0
_result_timer_fn   = None
_busy_frame        = 0
_job_start_times   = {}


_DEBOUNCE_DELAY = 0.25
_debounce_fn       = None
_pending_dispatch    = False
_stretch_params_dirty = False
_job_hashes_sent     = {}


def _schedule_debounce():
    global _debounce_fn
    _cancel_debounce()

    def _fire():
        global _debounce_fn
        _debounce_fn = None
        if not is_calculating:
            update_batches_safe(bpy.context)
            _tag_redraw()
        return None

    _debounce_fn = _fire
    bpy.app.timers.register(_fire, first_interval=_DEBOUNCE_DELAY)


def _cancel_debounce():
    global _debounce_fn
    if _debounce_fn is not None:
        try:
            bpy.app.timers.unregister(_debounce_fn)
        except Exception:
            pass
        _debounce_fn = None


def sync_object_tex_settings(scene, include_texel=True):
    """Sync cached texture resolution (and optionally target texel) from scene objects."""
    for obj in scene.objects:
        if obj.name in _obj_cache and hasattr(obj, 'uv_id_props'):
            _obj_cache[obj.name]['tex_w'] = float(obj.uv_id_props.tex_res_x)
            _obj_cache[obj.name]['tex_h'] = float(obj.uv_id_props.tex_res_y)
            if include_texel:
                _obj_cache[obj.name]['target_texel'] = float(obj.uv_id_props.stretch_internal_texel)


def clear_2d_caches(context, clear_obj_cache=True):
    """Clear 2D overlay batches, preserving _obj_cache and worker polling if 3D stretch is active."""
    global _classify_valid
    from . import draw_3d
    props_3d = getattr(context.scene, 'uv_3d_seam_props', None)
    stretch_3d_active = bool(props_3d and not props_3d.is_muted and draw_3d.any_viewport_stretch_active())

    if clear_obj_cache:
        _intersect_batches['hatch']   = None
        _intersect_batches['checker'] = None
        _intersect_raw['hatch']       = None
        _intersect_raw['checker']     = None
        _classify_valid = False

    if not stretch_3d_active:
        _cancel_result_poller()
        if clear_obj_cache:
            _obj_cache.clear()
    else:
        stretch.clear_2d()


def rebuild_stretch(context):
    """Rebuild 2D and/or 3D stretch asynchronously via worker (with sync fallback)."""
    global _stretch_params_dirty, _pending_dispatch
    props = context.scene.uv_id_props
    props_3d = context.scene.uv_3d_seam_props
    from . import draw_3d

    stretch_2d_active = props.show_stretch and not props.is_muted
    stretch_3d_active = draw_3d.any_viewport_stretch_active() and not props_3d.is_muted
    if not stretch_2d_active and not stretch_3d_active:
        return

    if not _obj_cache:
        update_batches_safe(context)
        _tag_redraw()
        return

    if _result_timer_fn is not None:
        _stretch_params_dirty = True
        _pending_dispatch = True
        return

    if _dispatch_worker_job(props, do_classify=False, do_stretch=True):
        _stretch_params_dirty = False
        _start_result_poller()
    else:
        _stretch_params_dirty = False
        stretch.rebuild(props, _obj_cache, context)

    _tag_redraw()


def full_refresh(context):
    """Clear all caches and rebuild. Call when settings change (opacity, mode, etc.)."""
    global _classify_valid
    _cancel_result_poller()
    _obj_cache.clear()
    _isect_self_cache.clear()
    _isect_cross_cache.clear()
    _hatch_seg_cache.clear()
    _cross_hatch_seg_cache.clear()
    _intersect_batches['hatch']   = None
    _intersect_batches['checker'] = None
    _intersect_raw['hatch']       = None
    _intersect_raw['checker']     = None
    _classify_valid = False
    
    pkg = sys.modules.get(__package__)
    if pkg:
        pkg.clear_synced_objects()
        
    update_batches_safe(context)
    props = context.scene.uv_id_props
    if props.show_padding and not props.is_muted:
        _rebuild_padding_batches(props)
    try:
        for area in context.screen.areas:
            if area.type == 'IMAGE_EDITOR':
                area.tag_redraw()
    except Exception:
        pass


def _get_shader():
    global _shader
    if _shader is None:
        try:
            _shader = gpu.shader.from_builtin('SMOOTH_COLOR')
        except Exception:
            return None
    return _shader


def _uv_hash(bm, uv_layer):
    _pack = struct.pack
    h = 0
    for face in bm.faces:
        if face.hide: continue
        for loop in face.loops:
            uv = loop[uv_layer].uv
            h = (h * 1000003 ^ hash(_pack('2f', uv.x, uv.y))) & 0xFFFFFFFFFFFFFFFF
    return h

def _geo_hash(bm, eval_verts=None):
    _pack = struct.pack
    h = 0
    for face in bm.faces:
        if face.hide: continue
        for loop in face.loops:
            v_idx = loop.vert.index
            if eval_verts is not None and v_idx < len(eval_verts):
                x, y, z = eval_verts[v_idx]
            else:
                x, y, z = loop.vert.co.x, loop.vert.co.y, loop.vert.co.z
            h = (h * 1000003 ^ hash(_pack('3d', float(x), float(y), float(z)))) & 0xFFFFFFFFFFFFFFFF
    return h


def _mesh_connected_groups(bm):
    """Group faces by 3D edge connectivity, ignoring UV seams."""
    visited = set()
    groups  = []
    for seed in bm.faces:
        if seed.index in visited:
            continue
        group = set()
        stack = [seed]
        visited.add(seed.index)
        group.add(seed.index)
        while stack:
            curr = stack.pop()
            for edge in curr.edges:
                for lf in edge.link_faces:
                    if lf.index not in visited:
                        visited.add(lf.index)
                        group.add(lf.index)
                        stack.append(lf)
        groups.append(group)
    return groups


def _build_connected_id_coords(islands, topo_groups, group_offset, total_global_groups, alpha):
    """Build per-island UV ID triangle coords/colors from 3D-connected face groups."""
    face_to_color = {}
    for gi, group in enumerate(topo_groups):
        col = utils.get_distinct_color(
            group_offset + gi, total_global_groups, seed_offset=0.0, alpha=alpha
        )
        for fidx in group:
            face_to_color[fidx] = col

    coords, colors = [], []
    for isle in islands:
        if not isle.tris:
            continue
        col = None
        for fidx in getattr(isle, 'face_indices', ()):
            col = face_to_color.get(fidx)
            if col:
                break
        if not col:
            continue
        for tri in isle.tris:
            for v in tri:
                coords.append((v[0], v[1], 0.0))
                colors.append(col)
    return coords, colors


def _build_obj_data(obj, uv_id_mode, uv_id_alpha,
                    obj_index=0, total_objs=1,
                    eval_verts=None):
    _t_start = time.perf_counter()
    if obj.mode != 'EDIT':
        return None, None, None, None, None, None, None
    bm_copy = None
    try:
        bm_live = bmesh.from_edit_mesh(obj.data)
        bm_copy = bm_live.copy()
    except Exception:
        return None, None, None, None, None, None, None

    _t_copy = time.perf_counter()
    utils.log("timing_build", f"bm.copy: {(_t_copy - _t_start)*1000:.1f}ms")

    current_uv_hash = None
    current_geo_hash = None
    try:
        bm_copy.faces.ensure_lookup_table()
        bm_copy.edges.ensure_lookup_table()
        bm_copy.edges.index_update()
        bm_copy.verts.ensure_lookup_table()
        bm_copy.verts.index_update()
        if len(bm_copy.faces) == 0:
            return None, None, None, None, None, None, None

        uv_layer     = bm_copy.loops.layers.uv.verify()
        current_uv_hash = _uv_hash(bm_copy, uv_layer)
        current_geo_hash = _geo_hash(bm_copy, eval_verts)
        
        _t_hash = time.perf_counter()
        utils.log("timing_build", f"_hashes: {(_t_hash - _t_copy)*1000:.1f}ms")

        cached = _obj_cache.get(obj.name)
        uv_same = cached and cached.get('hash') == current_uv_hash
        geo_same = cached and cached.get('geo_hash') == current_geo_hash
        geo_dirty = cached.get('_geo_dirty', False) if cached else False
        utils.log("id_cache", f"{obj.name}: uv_same={uv_same} geo_same={geo_same} dirty={geo_dirty} cur_geo={current_geo_hash} cached_geo={cached.get('geo_hash') if cached else 'N/A'}")
        if uv_same and geo_same and not geo_dirty:
            utils.log("id_cache", f"{obj.name}: hit (uv={current_uv_hash}, geo={current_geo_hash})")
            return (current_uv_hash, current_geo_hash), None, None, None, None, None, None
        if uv_same and geo_same and geo_dirty:
            # False alarm: depsgraph reported geometry changed but hash is identical.
            # Clear dirty flag and skip expensive island extraction.
            cached['_geo_dirty'] = False
            utils.log("id_cache", f"{obj.name}: false alarm — hash unchanged, clearing dirty")
            return (current_uv_hash, current_geo_hash), None, None, None, None, None, None

        obj_seed = utils.get_string_hash(obj.name)
        islands  = intersect.extract_islands(
            bm_copy, uv_layer, uv_id_alpha, obj_seed, utils, obj.name, obj.matrix_world, eval_verts
        )
        
        _t_extract = time.perf_counter()
        utils.log("timing_build", f"extract_islands: {(_t_extract - _t_hash)*1000:.1f}ms")

        utils.log("id_extract", (
            f"{obj.name}: {len(islands)} islands, "
            f"{sum(len(i.tris) for i in islands)} tris, "
            f"{sum(len(i.boundary_segs) for i in islands)} boundary_segs"
        ))

        face_count = len(bm_copy.faces)
        topo_groups = None
        if uv_id_mode == 'CONNECTED':
            if (cached and geo_same
                    and cached.get('face_count') == face_count
                    and cached.get('topo_groups') is not None):
                topo_groups = cached['topo_groups']
            else:
                try:
                    topo_groups = _mesh_connected_groups(bm_copy)
                except Exception:
                    topo_groups = [set(f.index for f in bm_copy.faces)]

        coords, colors = [], []

        if uv_same and not geo_same:
            # 3D position changed, but UVs didn't. We can reuse UV ID colours from cache.
            if cached and cached.get('id_coords'):
                coords = cached['id_coords']
                colors = cached['id_rgba']
        
        if not coords and uv_id_mode == 'OBJECT':
            obj_col = utils.get_distinct_color(
                obj_index, total_objs, seed_offset=0.0, alpha=uv_id_alpha
            )
            for isle in islands:
                for tri in isle.tris:
                    for v in tri:
                        coords.append((v[0], v[1], 0.0))
                        colors.append(obj_col)

        _t_groups = time.perf_counter()
        utils.log("timing_build", f"groups_and_coords: {(_t_groups - _t_extract)*1000:.1f}ms")

        # Batch compilation is deferred to draw_callback for safety during file load
        return (current_uv_hash, current_geo_hash), None, islands, list(coords), list(colors), face_count, topo_groups

    except Exception as e:
        utils.log("build", f"error ({obj.name}): {e}")
        return (current_uv_hash, current_geo_hash), None, None, None, None, None, None
    finally:
        if bm_copy:
            bm_copy.free()


def _serialize_islands_for_worker(tiled):
    """Pack cached island data for the worker, bundling previous classify cache state."""
    pkg = sys.modules.get(__package__)

    if pkg and hasattr(pkg, 'evict_stale_synced_objects'):
        pkg.evict_stale_synced_objects(set(_obj_cache.keys()))

    objects = []
    for name, cache in _obj_cache.items():
        islands = cache.get('islands') or []
        prev_self = _isect_self_cache.get(name, {})
        cur_hash = (cache.get('hash'), cache.get('geo_hash'))

        synced = pkg.get_synced_hash(name) if pkg else None
        
        clear_stretch = False
        if type(synced) is tuple and len(synced) == 2:
            clear_stretch = (synced[1] != cur_hash[1])
        else:
            clear_stretch = True

        if synced == cur_hash:
            ser_islands = None
        else:
            ser_islands = []
            for isle in islands:

                flat_tris = [
                    (t[0][0], t[0][1], t[1][0], t[1][1], t[2][0], t[2][1])
                    for t in isle.tris
                ]
                flat_segs = [
                    (s[0][0], s[0][1], s[1][0], s[1][1])
                    for s in isle.boundary_segs
                ]
                ser_islands.append({
                    'flat_tris':    flat_tris,
                    'flat_segs':    flat_segs,
                    'color':        isle.color,
                    'object_name':  isle.object_name,
                    'uv_key':       isle.uv_key,
                    'geo_key':      getattr(isle, 'geo_key', None),
                    'local_key':    isle.local_key,
                    'ref_a':        isle.ref_a,
                    'ref_b':        isle.ref_b,
                    'jacobians':    getattr(isle, 'jacobians', []),
                    'uv_area':      isle.uv_area,
                    'surface_area': isle.surface_area,
                    'aabb':         isle.aabb,
                })

        utils.log("async", f"ipc: {name} synced={synced is not None} cur_geo={cur_hash[1]} synced_geo={synced[1] if type(synced) is tuple and len(synced)==2 else 'N/A'} clear_stretch={clear_stretch} sending_islands={ser_islands is not None}")

        objects.append({
            'name':      name,
            'hash':      cur_hash,
            'islands':   ser_islands,
            'clear_stretch': clear_stretch,
            'prev_self': {
                'inter_idx':   prev_self.get('inter_idx'),
                'stack_idx':   prev_self.get('stack_idx'),
                'uv_key_hash': prev_self.get('uv_key_hash'),
                'inter_pairs': prev_self.get('inter_pairs'),
                'island_keys': prev_self.get('island_keys'),
                'pair_cache':  prev_self.get('pair_cache'),
            },
        })


    cross_prev = {}
    for pair_key, entry in _isect_cross_cache.items():
        cross_prev[pair_key] = {
            'inter_a':       entry.get('inter_a'),
            'inter_b':       entry.get('inter_b'),
            'stack_a':       entry.get('stack_a'),
            'stack_b':       entry.get('stack_b'),
            'uv_hash':       entry.get('uv_hash'),
            'inter_pairs':   entry.get('inter_pairs'),
            'island_keys_a': entry.get('island_keys_a'),
            'island_keys_b': entry.get('island_keys_b'),
            'pair_cache':    entry.get('pair_cache'),
        }

    return objects, cross_prev


def _dispatch_worker_job(props, do_classify=None, do_stretch=None):
    """Sync island data (Delta-IPC) and dispatch a unified compute job to the worker."""
    global _classify_job_id, _stretch_job_id
    pkg = sys.modules.get(__package__)
    if pkg is None:
        return False

    if pkg.get_worker_process() is None or pkg.get_worker_process().poll() is not None:
        pkg.start_worker()

    if do_classify is None:
        do_classify = props.show_intersect and not props.is_muted
    if do_stretch is None:
        from . import draw_3d
        props_3d = bpy.context.scene.uv_3d_seam_props
        stretch_3d_active = draw_3d.any_viewport_stretch_active() and not props_3d.is_muted
        do_stretch  = (props.show_stretch and not props.is_muted) or stretch_3d_active
    tiled = (props.intersect_uv_mode == 'TILED')
    objects, cross_prev = _serialize_islands_for_worker(tiled)

    if do_stretch:
        for obj_entry in objects:
            cache = _obj_cache.get(obj_entry['name'])
            if cache:
                obj_entry['tex_w']        = cache.get('tex_w', 1024.0)
                obj_entry['tex_h']        = cache.get('tex_h', 1024.0)
                obj_entry['target_texel'] = cache.get('target_texel', 0.0)

    job_id = pkg.next_job_id()

    if do_classify:
        _classify_job_id = job_id
    if do_stretch:
        _stretch_job_id = job_id
        
    _job_hashes_sent[job_id] = {obj['name']: obj['hash'] for obj in objects}

    ok = pkg.send_job({
        'id':          job_id,
        'type':        'compute',
        'objects':     objects,
        'tiled':       tiled,
        'cross_prev':  cross_prev if do_classify else {},
        'do_classify': do_classify,
        'do_stretch':  do_stretch,
    })
    
    _job_start_times[job_id] = time.time()
    
    utils.log("async", f"worker job dispatched id={job_id} ok={ok} "
              f"classify={do_classify} stretch={do_stretch}")
    return ok


def _start_result_poller():
    """Start or keep alive a unified timer that polls for any worker result."""
    global _result_timer_fn
    if _result_timer_fn is not None:
        return  # already running

    def _poll():
        global _result_timer_fn, _classify_job_id, _stretch_job_id, _busy_frame, _pending_dispatch
        pkg = sys.modules.get(__package__)
        if pkg is None:
            _result_timer_fn = None
            return None

        proc = pkg.get_worker_process()
        if proc is None or proc.poll() is not None:
            _classify_job_id = 0
            _stretch_job_id = 0
            _result_timer_fn = None
            _pending_dispatch = False
            _tag_redraw()
            return None

        results = pkg.get_worker_results()
        got_any = len(results) > 0

        for result in results:

            got_any = True
            rtype = result.get('type')
            rid   = result.get('id')

            if rtype == 'error':
                utils.log("async", f"worker error: {result.get('msg')}")
                if rid == _classify_job_id: _classify_job_id = 0
                if rid == _stretch_job_id: _stretch_job_id = 0
            elif rtype == 'compute_result':
                is_latest = False
                if rid == _classify_job_id:
                    _classify_job_id = 0
                    is_latest = True
                if rid == _stretch_job_id:
                    _stretch_job_id = 0
                    is_latest = True
                
                if is_latest:
                    _apply_worker_result(result)
                else:
                    utils.log("async", f"discarding obsolete result job_id={rid}")
                    _job_hashes_sent.pop(rid, None)
            else:
                utils.log("async", f"discarding stale/unknown result type={rtype} id={rid}")

        if not got_any:
            # Nothing ready — keep polling if jobs are still in flight
            if _classify_job_id == 0 and _stretch_job_id == 0:
                _result_timer_fn = None
                return None
            _busy_frame += 1
            _tag_redraw()
            return 0.05

        if _classify_job_id != 0 or _stretch_job_id != 0:
            _busy_frame += 1
            return 0.05

        _result_timer_fn = None
        
        if _pending_dispatch:
            _pending_dispatch = False
            def _fire_now():
                if not is_calculating:
                    update_batches_safe(bpy.context)
                    _tag_redraw()
                return None
            bpy.app.timers.register(_fire_now)
            
        return None

    _result_timer_fn = _poll
    bpy.app.timers.register(_poll, first_interval=0.05)


def _cancel_result_poller():
    global _result_timer_fn, _classify_job_id, _stretch_job_id, _pending_dispatch, _stretch_params_dirty, _job_hashes_sent
    if _result_timer_fn is not None:
        try:
            bpy.app.timers.unregister(_result_timer_fn)
        except Exception:
            pass
        _result_timer_fn = None
    _classify_job_id = 0
    _stretch_job_id = 0
    _pending_dispatch = False
    _stretch_params_dirty = False
    _job_hashes_sent.clear()


def is_worker_busy():
    return _classify_job_id != 0 or _stretch_job_id != 0

def get_busy_frame():
    return _busy_frame


def _tag_redraw():
    """Ask all IMAGE_EDITOR areas to repaint."""
    try:
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type in {'IMAGE_EDITOR', 'VIEW_3D'}:
                    area.tag_redraw()
    except Exception:
        pass


def _apply_worker_result(result):
    """Apply a compute_result from the worker (classify and/or stretch)."""
    job_id = result.get('id')
    
    pkg = sys.modules.get(__package__)
    if pkg:
        hashes = _job_hashes_sent.pop(job_id, {})
        for name, h in hashes.items():
            pkg.mark_synced(name, h)
            utils.log("async", f"mark_synced '{name}' geo_hash={h[1] if type(h) is tuple and len(h)==2 else h}")
    
    start_time = _job_start_times.pop(job_id, None)
    if start_time is not None:
        duration = (time.time() - start_time) * 1000.0
        utils.log("timing", f"async job {job_id} round-trip={duration:.1f}ms")

    # ── Classify ──
    if 'self_results' in result:
        self_results  = result.get('self_results', {})
        cross_results = result.get('cross_results', {})

        for name, entry in self_results.items():
            if name in _obj_cache:
                _isect_self_cache[name] = entry

        for pair_key, entry in cross_results.items():
            _isect_cross_cache[pair_key] = entry


        for name in list(_isect_self_cache):
            if name not in _obj_cache:
                del _isect_self_cache[name]
        active_pairs = set()
        names = list(_obj_cache.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                na, nb = names[i], names[j]
                active_pairs.add((na, nb) if na <= nb else (nb, na))
        for pk in list(_isect_cross_cache):
            if pk not in active_pairs:
                del _isect_cross_cache[pk]

        try:
            props = bpy.context.scene.uv_id_props
            if props.show_intersect and not props.is_muted:
                _rebuild_hatch_from_cache(props)
        except Exception:
            pass

        utils.log("async", f"classify result applied, job_id={job_id}")

    # ── Stretch ──
    if 'stretch_results' in result:
        stretch_data = result.get('stretch_results', {})
        if stretch_data:
            stretch.rebuild_from_worker_data(stretch_data, _obj_cache, bpy.context)
        utils.log("async", f"stretch result applied, job_id={job_id}")

    _tag_redraw()


def _rebuild_hatch_from_cache(props):
    """Rebuild hatch/checker GPU batches from classify caches (no re-classification)."""
    global _inter_island_tris, _inter_gray, _inter_threshold, _classify_valid

    shader   = _get_shader()
    opacity  = props.intersect_opacity
    tiled    = (props.intersect_uv_mode == 'TILED')

    all_islands_flat = [
        isle
        for cache in _obj_cache.values()
        if cache.get('islands')
        for isle in cache['islands']
    ]

    global_inter       = set()
    global_stack       = set()
    global_inter_pairs = set()

    obj_names    = list(_obj_cache.keys())
    base_indices = {}
    idx = 0
    for name, cache in _obj_cache.items():
        base_indices[name] = idx
        idx += len(cache.get('islands') or [])

    for name in obj_names:
        entry = _isect_self_cache.get(name)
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
            na, nb   = obj_names[i], obj_names[j]
            pair_key = (na, nb) if na <= nb else (nb, na)
            entry    = _isect_cross_cache.get(pair_key)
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
    for name, cache in _obj_cache.items():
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
            if key is not None and key in _hatch_seg_cache:
                segs = _hatch_seg_cache[key]; _hits += 1
            else:
                segs = intersect.generate_hatch(isle.tris)
                if key is not None:
                    _hatch_seg_cache[key] = segs
                _miss += 1
            for p1, p2 in segs:
                hatch_coords.extend(((p1[0], p1[1], 0.0), (p2[0], p2[1], 0.0)))
                hatch_colors.extend((hc, hc))
        if fi in global_stack:
            if key is not None and key in _cross_hatch_seg_cache:
                cross_segs = _cross_hatch_seg_cache[key]; _hits += 1
            else:
                cross_segs = intersect.generate_cross_hatch(isle.tris)
                if key is not None:
                    _cross_hatch_seg_cache[key] = cross_segs
                _miss += 1
            for p1, p2 in cross_segs:
                checker_coords.extend(((p1[0], p1[1], 0.0), (p2[0], p2[1], 0.0)))
                checker_colors.extend((checker_col, checker_col))

    for dead in [k for k in _hatch_seg_cache       if k not in live_keys]:
        del _hatch_seg_cache[dead]
    for dead in [k for k in _cross_hatch_seg_cache if k not in live_keys]:
        del _cross_hatch_seg_cache[dead]

    _intersect_raw['hatch']   = (hatch_coords, hatch_colors) if hatch_coords else None
    _intersect_raw['checker'] = (checker_coords, checker_colors) if checker_coords else None
    _intersect_batches['hatch']   = None
    _intersect_batches['checker'] = None

    # Offscreen tris
    _build_offscreen_tris(all_islands_flat, global_inter, global_inter_pairs,
                          tile_crossing_flat, tiled)
    _classify_valid = True
    utils.log("async", f"hatch rebuilt: hatch_segs={len(hatch_coords)//2} "
              f"stack={len(global_stack)} hits={_hits} miss={_miss}")


def _island_in_tile0(isle):
    cx = (isle.aabb[0] + isle.aabb[2]) * 0.5
    cy = (isle.aabb[1] + isle.aabb[3]) * 0.5
    return (math.floor(cx) == 0 and math.floor(cy) == 0)


def _build_offscreen_tris(all_islands_flat, global_inter, global_inter_pairs,
                          tile_crossing_flat, tiled):
    """Populate _inter_island_tris for the offscreen red-fill pass."""
    global _inter_island_tris, _inter_gray, _inter_threshold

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

    _inter_gray      = 1.0 / (n_unique + 1) if n_unique > 0 else 0.5
    _inter_threshold = _inter_gray * 1.5
    _inter_island_tris = [tri for tris in inter_tris_raw for tri in tris]
    offscreen.mark_dirty()


def _sync_classify(props):
    """Run classify synchronously, then rebuild batches from cache (fallback)."""
    utils.log("async", "sync classify fallback")
    tiled = (props.intersect_uv_mode == 'TILED')
    
    obj_names    = list(_obj_cache.keys())
    n_objs       = len(obj_names)

    for name in obj_names:
        cache    = _obj_cache[name]
        islands  = cache.get('islands') or []
        cur_hash = cache.get('hash')
        prev     = _isect_self_cache.get(name)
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
        _isect_self_cache[name] = {
            'uv_hash': cur_hash, 'inter_idx': inter_idx, 'stack_idx': stack_idx,
            'uv_key_hash': uv_kh, 'inter_pairs': i_pairs,
            'island_keys': island_keys, 'pair_cache': pair_cache
        }

    active_pairs = set()
    for i in range(n_objs):
        for j in range(i + 1, n_objs):
            na, nb   = obj_names[i], obj_names[j]
            pair_key = (na, nb) if na <= nb else (nb, na)
            active_pairs.add(pair_key)

            ca, cb = _obj_cache[na], _obj_cache[nb]
            ia, ib = ca.get('islands') or [], cb.get('islands') or []
            ha, hb = ca.get('hash'), cb.get('hash')

            prev = _isect_cross_cache.get(pair_key)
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
            _isect_cross_cache[pair_key] = {
                'ha': ha, 'hb': hb,
                'inter_a': r_a, 'inter_b': r_b, 'stack_a': s_a, 'stack_b': s_b,
                'uv_hash': uv_h, 'inter_pairs': i_pairs,
                'island_keys_a': keys_a, 'island_keys_b': keys_b,
                'pair_cache': pair_cache
            }

    for name in list(_isect_self_cache):
        if name not in _obj_cache:
            del _isect_self_cache[name]
    for pk in list(_isect_cross_cache):
        if pk not in active_pairs:
            del _isect_cross_cache[pk]

    _rebuild_hatch_from_cache(props)


def _rebuild_id_opacity(props):
    """Swap alpha in cached ID batch geometry — no reclassification or island re-extraction."""
    alpha  = props.opacity
    for cache in _obj_cache.values():
        coords = cache.get('id_coords')
        rgba   = cache.get('id_rgba')
        if not coords or not rgba:
            cache['id_batch'] = None
            continue
        cache['id_rgba'] = [(r, g, b, alpha) for r, g, b, _ in rgba]
        cache['id_batch'] = None


def _rebuild_intersect_opacity(props):
    """Rebuild hatch/checker batches with new opacity (no re-classification)."""
    if not _obj_cache:
        return

    opacity     = props.intersect_opacity
    checker_col = (1.0, 1.0, 1.0, opacity)


    all_islands_flat = [
        isle
        for cache in _obj_cache.values()
        if cache.get('islands')
        for isle in cache['islands']
    ]

    obj_names    = list(_obj_cache.keys())
    base_indices = {}
    idx = 0
    for name, cache in _obj_cache.items():
        base_indices[name] = idx
        idx += len(cache.get('islands') or [])


    global_inter = set()
    global_stack = set()

    for name in obj_names:
        entry = _isect_self_cache.get(name)
        if not entry:
            continue
        base = base_indices[name]
        for li in entry.get('inter_idx', ()):
            global_inter.add(base + li)
        for li in entry.get('stack_idx', ()):
            global_stack.add(base + li)

    for pair_key, entry in _isect_cross_cache.items():
        na, nb = pair_key
        if na not in base_indices or nb not in base_indices:
            continue
        base_a = base_indices[na]
        base_b = base_indices[nb]
        for li in entry.get('inter_a', ()):
            global_inter.add(base_a + li)
        for li in entry.get('inter_b', ()):
            global_inter.add(base_b + li)
        for li in entry.get('stack_a', ()):
            global_stack.add(base_a + li)
        for li in entry.get('stack_b', ()):
            global_stack.add(base_b + li)

    hatch_coords,   hatch_colors   = [], []
    checker_coords, checker_colors = [], []

    for fi, isle in enumerate(all_islands_flat):
        key = isle.uv_key
        if fi in global_inter:
            r, g, b, _ = isle.color
            hc   = (r, g, b, opacity)
            segs = _hatch_seg_cache.get(key) if key else None
            if segs is None:
                segs = intersect.generate_hatch(isle.tris)
                if key:
                    _hatch_seg_cache[key] = segs
            for p1, p2 in segs:
                hatch_coords.extend(((p1[0], p1[1], 0.0), (p2[0], p2[1], 0.0)))
                hatch_colors.extend((hc, hc))
        if fi in global_stack:
            cross = _cross_hatch_seg_cache.get(key) if key else None
            if cross is None:
                cross = intersect.generate_cross_hatch(isle.tris)
                if key:
                    _cross_hatch_seg_cache[key] = cross
            for p1, p2 in cross:
                checker_coords.extend(((p1[0], p1[1], 0.0), (p2[0], p2[1], 0.0)))
                checker_colors.extend((checker_col, checker_col))

    _intersect_raw['hatch']   = (hatch_coords, hatch_colors) if hatch_coords else None
    _intersect_raw['checker'] = (checker_coords, checker_colors) if checker_coords else None
    _intersect_batches['hatch']   = None
    _intersect_batches['checker'] = None

def _rebuild_padding_batches(props):
    padding.rebuild(props, _obj_cache)


def update_batches_safe(context):
    global is_calculating, _obj_cache, _pending_dispatch, _stretch_params_dirty, _classify_valid

    if is_calculating:
        return
    is_calculating = True
    _t0 = time.perf_counter()

    try:
        props        = context.scene.uv_id_props
        props_3d     = context.scene.uv_3d_seam_props
        uv_id_mode   = props.overlay_mode
        uv_id_alpha  = props.opacity
        any_changed  = False
        active_names = set()

        from . import draw_3d
        stretch_3d_active = draw_3d.any_viewport_stretch_active() and not props_3d.is_muted

        edit_objs = sorted(
            [o for o in context.scene.objects
             if o.type == 'MESH' and o.mode == 'EDIT'],
            key=lambda o: o.name
        )
        total_objs = len(edit_objs)

        for obj_index, obj in enumerate(edit_objs):
            active_names.add(obj.name)

            eval_verts = None
            if stretch_3d_active:
                try:
                    depsgraph = context.evaluated_depsgraph_get()
                    obj_eval = obj.evaluated_get(depsgraph)
                    mesh = obj_eval.data
                    eval_verts = numpy.empty((len(mesh.vertices) * 3,), dtype=numpy.float32)
                    mesh.vertices.foreach_get('co', eval_verts)
                    eval_verts = eval_verts.reshape(-1, 3)
                except Exception:
                    eval_verts = None

            new_hashes, new_id_batch, new_islands, new_id_coords, new_id_rgba, new_face_count, new_topo_groups = _build_obj_data(
                obj, uv_id_mode, uv_id_alpha, obj_index, total_objs,
                eval_verts=eval_verts
            )

            if new_hashes:
                new_uv_hash, new_geo_hash = new_hashes
            else:
                new_uv_hash, new_geo_hash = None, None

            if new_islands is not None:
                prev_cache = _obj_cache.get(obj.name)
                entry = {
                    'hash':      new_uv_hash,
                    'geo_hash':  new_geo_hash,
                    'id_batch':  new_id_batch,
                    'islands':   new_islands,
                    'id_coords': new_id_coords,
                    'id_rgba':   new_id_rgba,
                    'face_count': new_face_count,
                    'topo_groups': new_topo_groups,
                    'tex_w':     float(obj.uv_id_props.tex_res_x),
                    'tex_h':     float(obj.uv_id_props.tex_res_y),
                    'target_texel': float(obj.uv_id_props.stretch_internal_texel),
                }
                if new_id_coords and prev_cache:
                    entry['_connected_offset'] = prev_cache.get('_connected_offset')
                    entry['_connected_total'] = prev_cache.get('_connected_total')
                _obj_cache[obj.name] = entry
                # Keep classify caches — worker needs previous state for pair-cache diffs.
                any_changed = True
            elif new_uv_hash is not None and obj.name not in _obj_cache:
                any_changed = True
            else:
                # Check if worker is out of sync (e.g., after Undo reverted to a cached state)
                pkg = sys.modules.get(__package__)
                if pkg and pkg.get_synced_hash(obj.name) != (new_uv_hash, new_geo_hash):
                    any_changed = True

        for name in list(_obj_cache):
            if name not in active_names:
                del _obj_cache[name]
                _isect_self_cache.pop(name, None)
                for pk in list(_isect_cross_cache):
                    if name in pk:
                        del _isect_cross_cache[pk]
                any_changed = True

        if uv_id_mode == 'CONNECTED':
            active_edit_names = [o.name for o in edit_objs if o.name in _obj_cache]
            total_global_groups = max(
                sum(max(len(_obj_cache[n].get('topo_groups') or ()), 1) for n in active_edit_names),
                1
            )
            offset = 0
            for name in active_edit_names:
                cache = _obj_cache[name]
                groups = cache.get('topo_groups') or []
                needs_id_build = (
                    not cache.get('id_coords')
                    or cache.get('_connected_offset') != offset
                    or cache.get('_connected_total') != total_global_groups
                )
                if needs_id_build and cache.get('islands') and groups:
                    coords, colors = _build_connected_id_coords(
                        cache['islands'], groups, offset, total_global_groups, uv_id_alpha
                    )
                    cache['id_coords'] = coords
                    cache['id_rgba']   = colors
                    cache['id_batch']  = None
                cache['_connected_offset'] = offset
                cache['_connected_total']  = total_global_groups
                offset += max(len(groups), 1)
                
        stretch.clear_stale(active_names)


        if any_changed:
            _classify_valid = False

        needs_classify = props.show_intersect and not props.is_muted and (
            any_changed or (not _classify_valid and _result_timer_fn is None))
        
        needs_2d = (props.show_stretch and not props.is_muted) and (any_changed or _stretch_params_dirty or stretch._geo_batch is None)
        needs_3d = stretch_3d_active and (any_changed or _stretch_params_dirty or not stretch.has_valid_3d_batches(active_names))
        needs_stretch = needs_2d or needs_3d
        utils.log("async", f"dispatch: any_changed={any_changed} needs_classify={needs_classify} needs_2d={needs_2d} needs_3d={needs_3d} valid_3d={stretch.has_valid_3d_batches(active_names) if stretch_3d_active else 'N/A'}")

        if needs_classify or needs_stretch:
            # Skip if worker already busy; poller will trigger redraw on completion.
            if _result_timer_fn is not None:
                utils.log("async", "skipping dispatch — worker already busy")
                _pending_dispatch = True
            elif not _dispatch_worker_job(props, do_classify=needs_classify, do_stretch=needs_stretch):
                # Sync fallback
                if needs_classify:
                    _sync_classify(props)
                if needs_stretch:
                    _stretch_params_dirty = False
                    stretch.rebuild(props, _obj_cache, context)
            else:
                if needs_stretch:
                    _stretch_params_dirty = False
                _start_result_poller()


        if not (props.show_intersect and not props.is_muted):
            _intersect_batches['hatch']   = None
            _intersect_batches['checker'] = None
            _intersect_raw['hatch']       = None
            _intersect_raw['checker']     = None
            _classify_valid = False
            
        if not (props.show_stretch and not props.is_muted):
            # Only clear 2D batches if 2D is off
            stretch.clear_2d()
            
        if not stretch_3d_active:
            stretch.clear_3d()

        if props.show_padding and not props.is_muted:
            if any_changed or padding.batches['ok'] is None:
                _rebuild_padding_batches(props)
        else:
            padding.clear()

    except Exception as e:
        utils.log("update", f"error: {e}")
    finally:
        is_calculating = False
        utils.log("timing", f"update_batches={1000*(time.perf_counter()-_t0):.1f}ms")


@persistent
def depsgraph_update_handler(scene, depsgraph):
    prop = getattr(scene, "uv_id_props", None)
    prop_3d = getattr(scene, "uv_3d_seam_props", None)
    
    uv_active = prop and not prop.is_muted and (prop.show_uv_id or prop.show_intersect or prop.show_padding or prop.show_stretch)
    from . import draw_3d
    stretch_3d_active = prop_3d and not prop_3d.is_muted and draw_3d.any_viewport_stretch_active()
    
    if not uv_active and not stretch_3d_active:
        return

    if bpy.context.mode != 'EDIT_MESH':
        if _obj_cache:
            _obj_cache.clear()
            _isect_self_cache.clear()
            _isect_cross_cache.clear()
            _intersect_batches['hatch']   = None
            _intersect_batches['checker'] = None
            padding.clear()
            stretch.clear()
            stretch.clear_3d()

        global _inter_island_tris, _classify_valid
        _inter_island_tris = []
        _intersect_raw['hatch'] = None
        _intersect_raw['checker'] = None
        _classify_valid = False
        offscreen.mark_dirty()
        _cancel_debounce()
        try:
            for window in bpy.context.window_manager.windows:
                for area in window.screen.areas:
                    if area.type == 'IMAGE_EDITOR' or area.type == 'VIEW_3D':
                        area.tag_redraw()
        except Exception:
            pass
        return

    # Empty cache in edit mode → just entered edit or enabled an overlay.
    force_rebuild = False
    if not _obj_cache and (uv_active or stretch_3d_active):
        force_rebuild = True


    if not force_rebuild:
        for obj in bpy.context.scene.objects:
            if obj.type == 'MESH' and obj.mode == 'EDIT' and obj.name not in _obj_cache:
                force_rebuild = True
                break
                
    geometry_changed = False
    _changed_mesh_data_names = set()
    for u in depsgraph.updates:
        if u.is_updated_geometry:
            if isinstance(u.id, bpy.types.Mesh):
                geometry_changed = True
                _changed_mesh_data_names.add(u.id.name)
            elif isinstance(u.id, bpy.types.Object) and u.id.type == 'MESH':
                geometry_changed = True
                if u.id.data:
                    _changed_mesh_data_names.add(u.id.data.name)

    if geometry_changed and stretch_3d_active:
        stretch.fast_update_3d_positions(bpy.context)

    if geometry_changed:
        # Flag changed meshes as dirty instead of clearing hash immediately,
        # allowing _build_obj_data to catch false alarms from depsgraph.
        for name, cache in _obj_cache.items():
            obj = bpy.data.objects.get(name)
            if obj and obj.data and obj.data.name in _changed_mesh_data_names:
                cache['_geo_dirty'] = True
                utils.log("async", f"geo_dirty set for '{name}'")

    if not force_rebuild and not geometry_changed:
        return

    def _do_rebuild():
        if not is_calculating:
            update_batches_safe(bpy.context)
            _tag_redraw()

    # Empty cache → just entered edit mode, rebuild immediately.
    if not _obj_cache:
        _do_rebuild()
    else:
        _schedule_debounce()


def draw_callback():

    space = bpy.context.space_data
    if space and hasattr(space, 'overlay') and not space.overlay.show_overlays:
        return

    props = bpy.context.scene.uv_id_props
    if props.is_muted:
        return

    shader = _get_shader()

    try:
        gpu.state.blend_set('ALPHA')
        gpu.state.depth_test_set('NONE')
        shader.bind()


        if props.show_stretch:
            stretch.draw(props, shader, bpy.context)
            shader.bind()


        if props.show_uv_id:
            for cache in _obj_cache.values():
                b = cache.get('id_batch')
                if b is None and cache.get('id_coords'):
                    b = batch_for_shader(shader, 'TRIS', {"pos": cache['id_coords'], "color": cache['id_rgba']})
                    cache['id_batch'] = b
                    shader.bind()
                if b:
                    b.draw(shader)

        if props.show_intersect:
            gpu.state.line_width_set(2.0)
            
            if _intersect_batches['hatch'] is None and _intersect_raw.get('hatch'):
                coords, colors = _intersect_raw['hatch']
                _intersect_batches['hatch'] = batch_for_shader(shader, 'LINES', {"pos": coords, "color": colors})
                shader.bind()
            if _intersect_batches['hatch']:
                _intersect_batches['hatch'].draw(shader)

            if _intersect_batches['checker'] is None and _intersect_raw.get('checker'):
                coords, colors = _intersect_raw['checker']
                _intersect_batches['checker'] = batch_for_shader(shader, 'LINES', {"pos": coords, "color": colors})
                shader.bind()
            if _intersect_batches['checker']:
                _intersect_batches['checker'].draw(shader)


            if _inter_island_tris:
                utils.log("pass4", f"tris={len(_inter_island_tris)}")
                if offscreen.check_view_matrix():
                    offscreen.mark_dirty()
                offscreen.render(_inter_island_tris, shader, _inter_gray)
                offscreen.composite(props.intersect_opacity, _inter_threshold)
                shader.bind()  # restore after offscreen composite

        gpu.state.line_width_set(1.0)

        if props.show_padding:
            if padding.batches['ok']:
                padding.batches['ok'].draw(shader)
            if padding.batches['bad']:
                padding.batches['bad'].draw(shader)

    except Exception as e:
        utils.log_error("draw", e)
    finally:

        gpu.state.blend_set('NONE')
        gpu.state.depth_test_set('LESS_EQUAL')
        gpu.state.line_width_set(1.0)


def register():
    if depsgraph_update_handler not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(depsgraph_update_handler)


def unregister():
    global draw_handler, _shader
    global _inter_island_tris, _inter_gray, _inter_threshold, _classify_valid

    if draw_handler:
        bpy.types.SpaceImageEditor.draw_handler_remove(draw_handler, 'WINDOW')
        draw_handler = None

    if depsgraph_update_handler in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(depsgraph_update_handler)

    _cancel_debounce()
    _cancel_result_poller()

    offscreen.free()
    padding.clear()
    stretch.clear()

    if _obj_cache is not None: _obj_cache.clear()
    if _isect_self_cache is not None: _isect_self_cache.clear()
    if _isect_cross_cache is not None: _isect_cross_cache.clear()
    if _hatch_seg_cache is not None: _hatch_seg_cache.clear()
    if _cross_hatch_seg_cache is not None: _cross_hatch_seg_cache.clear()
    if _intersect_batches is not None:
        _intersect_batches['hatch']   = None
        _intersect_batches['checker'] = None
    if _intersect_raw is not None:
        _intersect_raw['hatch']   = None
        _intersect_raw['checker'] = None
    _classify_valid    = False
    _inter_island_tris = []
    _inter_gray        = 0.5
    _inter_threshold   = 0.6
    _shader            = None
    utils.log_clear()


