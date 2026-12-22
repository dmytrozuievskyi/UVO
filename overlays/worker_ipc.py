import time
import bpy

from .. import utils

_classify_job_id     = 0
_stretch_job_id      = 0
_result_timer_fn     = None
_busy_frame          = 0
_job_start_times     = {}
_pending_dispatch    = False
_stretch_params_dirty = False
_job_hashes_sent     = {}


def serialize_islands(obj_cache, isect_self_cache, isect_cross_cache, tiled):
    """Pack cached island data for the worker, bundling previous classify cache state."""
    pkg = utils.get_addon_module()

    if pkg and hasattr(pkg, 'evict_stale_synced_objects'):
        pkg.evict_stale_synced_objects(set(obj_cache.keys()))

    objects = []
    for name, cache in obj_cache.items():
        islands   = cache.get('islands') or []
        prev_self = isect_self_cache.get(name, {})
        cur_hash  = (cache.get('hash'), cache.get('geo_hash'))

        synced = pkg.get_synced_hash(name) if pkg else None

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
                entry = {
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
                }
                if getattr(isle, 'uv_tris', None) is not None:
                    entry['flat_uv_tris'] = [
                        (t[0][0], t[0][1], t[1][0], t[1][1], t[2][0], t[2][1])
                        for t in isle.uv_tris
                    ]
                ser_islands.append(entry)

        utils.log("async", f"ipc: {name} synced={synced is not None} cur_geo={cur_hash[1]} synced_geo={synced[1] if type(synced) is tuple and len(synced)==2 else 'N/A'} clear_stretch={clear_stretch} sending_islands={ser_islands is not None}")

        objects.append({
            'name':          name,
            'hash':          cur_hash,
            'islands':       ser_islands,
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
    for pair_key, entry in isect_cross_cache.items():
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


def dispatch(props, obj_cache, isect_self_cache, isect_cross_cache,
             stretch_3d_active=False, do_classify=None, do_stretch=None):
    """Sync island data (Delta-IPC) and dispatch a unified compute job to the worker."""
    global _classify_job_id, _stretch_job_id
    pkg = utils.get_addon_module()
    if pkg is None:
        return False

    if pkg.get_worker_process() is None or pkg.get_worker_process().poll() is not None:
        pkg.start_worker()

    if do_classify is None:
        do_classify = props.show_intersect and not props.is_muted
    if do_stretch is None:
        do_stretch = (props.show_stretch and not props.is_muted) or stretch_3d_active
    tiled = (props.intersect_uv_mode == 'TILED')
    objects, cross_prev = serialize_islands(
        obj_cache, isect_self_cache, isect_cross_cache, tiled
    )

    if do_stretch:
        for obj_entry in objects:
            cache = obj_cache.get(obj_entry['name'])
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


def start_poller(on_result, on_pending):
    """Start or keep alive a unified timer that polls for any worker result."""
    global _result_timer_fn
    if _result_timer_fn is not None:
        return

    def _poll():
        global _result_timer_fn, _classify_job_id, _stretch_job_id, _busy_frame, _pending_dispatch
        pkg = utils.get_addon_module()
        if pkg is None:
            _result_timer_fn = None
            return None

        proc = pkg.get_worker_process()
        if proc is None or proc.poll() is not None:
            _classify_job_id = 0
            _stretch_job_id = 0
            _result_timer_fn = None
            _pending_dispatch = False
            utils.tag_areas_redraw({'IMAGE_EDITOR', 'VIEW_3D'})
            return None

        results = pkg.get_worker_results()
        got_any = len(results) > 0

        for result in results:
            got_any = True
            rtype = result.get('type')
            rid   = result.get('id')

            if rtype == 'error':
                utils.log("async", f"worker error: {result.get('msg')}")
                if rid == _classify_job_id:
                    _classify_job_id = 0
                if rid == _stretch_job_id:
                    _stretch_job_id = 0
            elif rtype == 'compute_result':
                is_latest = False
                if rid == _classify_job_id:
                    _classify_job_id = 0
                    is_latest = True
                if rid == _stretch_job_id:
                    _stretch_job_id = 0
                    is_latest = True

                if is_latest:
                    on_result(result)
                else:
                    utils.log("async", f"discarding obsolete result job_id={rid}")
                    _job_hashes_sent.pop(rid, None)
            else:
                utils.log("async", f"discarding stale/unknown result type={rtype} id={rid}")

        if not got_any:
            if _classify_job_id == 0 and _stretch_job_id == 0:
                _result_timer_fn = None
                return None
            _busy_frame += 1
            utils.tag_areas_redraw({'IMAGE_EDITOR', 'VIEW_3D'})
            return 0.05

        if _classify_job_id != 0 or _stretch_job_id != 0:
            _busy_frame += 1
            return 0.05

        _result_timer_fn = None

        if _pending_dispatch:
            _pending_dispatch = False
            bpy.app.timers.register(on_pending)

        return None

    _result_timer_fn = _poll
    bpy.app.timers.register(_poll, first_interval=0.05)


def cancel_poller():
    global _result_timer_fn, _classify_job_id, _stretch_job_id
    global _pending_dispatch, _stretch_params_dirty, _job_hashes_sent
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


def is_busy():
    return _classify_job_id != 0 or _stretch_job_id != 0


def is_poller_active():
    return _result_timer_fn is not None


def get_busy_frame():
    return _busy_frame


def mark_pending_dispatch():
    global _pending_dispatch
    _pending_dispatch = True


def set_stretch_params_dirty(dirty: bool):
    global _stretch_params_dirty
    _stretch_params_dirty = dirty


def is_stretch_params_dirty() -> bool:
    return _stretch_params_dirty


def consume_job_metadata(job_id):
    """Pop sent hashes and elapsed start time for a finished job."""
    hashes = _job_hashes_sent.pop(job_id, {})
    start_time = _job_start_times.pop(job_id, None)
    return hashes, start_time
