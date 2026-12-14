import bpy
import gpu
import time
from gpu_extras.batch import batch_for_shader
from bpy.app.handlers import persistent

from .. import utils
from . import shaders
from . import offscreen
from . import padding
from . import stretch
from . import mesh_data
from . import intersect_cache
from . import worker_ipc
from . import draw_3d

draw_handler   = None
is_calculating = False

# {obj_name: {hash, geo_hash, id_batch, islands, id_coords, id_rgba, face_count, vert_count, topo_modified, topo_groups, tex_w, tex_h, target_texel}}
_obj_cache = {}

_DEBOUNCE_DELAY = 0.25
_debounce_fn    = None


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
    props_3d = getattr(context.scene, 'uv_3d_seam_props', None)
    stretch_3d_active = bool(props_3d and not props_3d.is_muted and draw_3d.any_viewport_stretch_active())

    if clear_obj_cache:
        intersect_cache.clear_batches()

    if not stretch_3d_active:
        worker_ipc.cancel_poller()
        if clear_obj_cache:
            _obj_cache.clear()
    else:
        stretch.clear_2d()


def _on_pending_timer():
    if not is_calculating:
        update_batches_safe(bpy.context)
        _tag_redraw()
    return None


def _apply_worker_result(result):
    """Apply a compute_result from the worker (classify and/or stretch)."""
    job_id = result.get('id')

    hashes, start_time = worker_ipc.consume_job_metadata(job_id)
    pkg = utils.get_addon_module()
    if pkg:
        for name, h in hashes.items():
            pkg.mark_synced(name, h)
            utils.log("async", f"mark_synced '{name}' geo_hash={h[1] if type(h) is tuple and len(h)==2 else h}")

    if start_time is not None:
        duration = (time.time() - start_time) * 1000.0
        utils.log("timing", f"async job {job_id} round-trip={duration:.1f}ms")

    if 'self_results' in result:
        props = getattr(bpy.context.scene, 'uv_id_props', None)
        intersect_cache.apply_worker_results(
            result.get('self_results', {}),
            result.get('cross_results', {}),
            _obj_cache,
            props,
        )
        utils.log("async", f"classify result applied, job_id={job_id}")

    if 'stretch_results' in result:
        stretch_data = result.get('stretch_results', {})
        if stretch_data:
            stretch.rebuild_from_worker_data(stretch_data, _obj_cache, bpy.context)
        utils.log("async", f"stretch result applied, job_id={job_id}")

    _tag_redraw()


def rebuild_stretch(context):
    """Rebuild 2D and/or 3D stretch asynchronously via worker (with sync fallback)."""
    props = context.scene.uv_id_props
    props_3d = context.scene.uv_3d_seam_props

    stretch_2d_active = props.show_stretch and not props.is_muted
    stretch_3d_active = draw_3d.any_viewport_stretch_active() and not props_3d.is_muted
    if not stretch_2d_active and not stretch_3d_active:
        return

    if not _obj_cache:
        update_batches_safe(context)
        _tag_redraw()
        return

    if worker_ipc.is_poller_active():
        worker_ipc.set_stretch_params_dirty(True)
        worker_ipc.mark_pending_dispatch()
        return

    if worker_ipc.dispatch(
        props, _obj_cache, intersect_cache.self_cache, intersect_cache.cross_cache,
        stretch_3d_active=stretch_3d_active, do_classify=False, do_stretch=True,
    ):
        worker_ipc.set_stretch_params_dirty(False)
        worker_ipc.start_poller(_apply_worker_result, _on_pending_timer)
    else:
        worker_ipc.set_stretch_params_dirty(False)
        stretch.rebuild(props, _obj_cache, context)

    _tag_redraw()


def full_refresh(context):
    """Clear all caches and rebuild. Call when settings change (opacity, mode, etc.)."""
    worker_ipc.cancel_poller()
    _obj_cache.clear()
    intersect_cache.clear_all()

    pkg = utils.get_addon_module()
    if pkg:
        pkg.clear_synced_objects()

    update_batches_safe(context)
    props = context.scene.uv_id_props
    if props.show_padding and not props.is_muted:
        _rebuild_padding_batches(props)
    utils.tag_areas_redraw('IMAGE_EDITOR', context)


def _tag_redraw():
    """Ask all IMAGE_EDITOR and VIEW_3D areas to repaint."""
    utils.tag_areas_redraw({'IMAGE_EDITOR', 'VIEW_3D'})


def is_worker_busy():
    return worker_ipc.is_busy()


def get_busy_frame():
    return worker_ipc.get_busy_frame()


def _rebuild_id_opacity(props):
    """Swap alpha in cached ID batch geometry — no reclassification or island re-extraction."""
    alpha = props.opacity
    for cache in _obj_cache.values():
        coords = cache.get('id_coords')
        rgba   = cache.get('id_rgba')
        if not coords or not rgba:
            cache['id_batch'] = None
            continue
        cache['id_rgba']  = [(r, g, b, alpha) for r, g, b, _ in rgba]
        cache['id_batch'] = None


def _rebuild_intersect_opacity(props):
    """Swap alpha in cached hatch/checker geometry — no reclassification."""
    intersect_cache.rebuild_opacity(props)


def _rebuild_padding_batches(props):
    padding.rebuild(props, _obj_cache)


def update_batches_safe(context):
    global is_calculating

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

        stretch_3d_active = draw_3d.any_viewport_stretch_active() and not props_3d.is_muted

        edit_objs = sorted(
            [o for o in context.scene.objects
             if o.type == 'MESH' and o.mode == 'EDIT'],
            key=lambda o: o.name
        )
        total_objs = len(edit_objs)

        for obj_index, obj in enumerate(edit_objs):
            active_names.add(obj.name)
            prev_cache = _obj_cache.get(obj.name)

            new_hashes, new_id_batch, new_islands, new_id_coords, new_id_rgba, new_face_count, new_topo_groups, new_vert_count, new_topo_modified = mesh_data.build_obj_data(
                obj, uv_id_mode, uv_id_alpha,
                cached=prev_cache, obj_index=obj_index, total_objs=total_objs,
                use_eval_verts=stretch_3d_active, context=context
            )

            if new_hashes:
                new_uv_hash, new_geo_hash = new_hashes
            else:
                new_uv_hash, new_geo_hash = None, None

            if new_islands is not None:
                entry = {
                    'hash':          new_uv_hash,
                    'geo_hash':      new_geo_hash,
                    'id_batch':      new_id_batch,
                    'islands':       new_islands,
                    'id_coords':     new_id_coords,
                    'id_rgba':       new_id_rgba,
                    'face_count':    new_face_count,
                    'vert_count':    new_vert_count,
                    'topo_modified': new_topo_modified,
                    'topo_groups':   new_topo_groups,
                    'tex_w':         float(obj.uv_id_props.tex_res_x),
                    'tex_h':         float(obj.uv_id_props.tex_res_y),
                    'target_texel':  float(obj.uv_id_props.stretch_internal_texel),
                }
                if new_id_coords and prev_cache:
                    entry['_connected_offset'] = prev_cache.get('_connected_offset')
                    entry['_connected_total']  = prev_cache.get('_connected_total')
                _obj_cache[obj.name] = entry
                any_changed = True
            elif new_uv_hash is not None and obj.name not in _obj_cache:
                any_changed = True
            else:
                if prev_cache and prev_cache.get('topo_modified', False) != new_topo_modified:
                    prev_cache['topo_modified'] = new_topo_modified
                    stretch.set_3d_topo_modified(obj.name, new_topo_modified)
                pkg = utils.get_addon_module()
                if pkg and pkg.get_synced_hash(obj.name) != (new_uv_hash, new_geo_hash):
                    any_changed = True

        for name in list(_obj_cache):
            if name not in active_names:
                del _obj_cache[name]
                intersect_cache.evict_object(name)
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
                    coords, colors = mesh_data.build_connected_id_coords(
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
            intersect_cache.classify_valid = False

        needs_classify = props.show_intersect and not props.is_muted and (
            any_changed or (not intersect_cache.classify_valid and not worker_ipc.is_poller_active()))

        needs_2d = (props.show_stretch and not props.is_muted) and (
            any_changed or worker_ipc.is_stretch_params_dirty() or stretch._geo_batch is None)
        needs_3d = stretch_3d_active and (
            any_changed or worker_ipc.is_stretch_params_dirty() or not stretch.has_valid_3d_batches(active_names))
        needs_stretch = needs_2d or needs_3d
        utils.log("async", f"dispatch: any_changed={any_changed} needs_classify={needs_classify} needs_2d={needs_2d} needs_3d={needs_3d} valid_3d={stretch.has_valid_3d_batches(active_names) if stretch_3d_active else 'N/A'}")

        if needs_classify or needs_stretch:
            if worker_ipc.is_poller_active():
                utils.log("async", "skipping dispatch — worker already busy")
                worker_ipc.mark_pending_dispatch()
            elif not worker_ipc.dispatch(
                props, _obj_cache, intersect_cache.self_cache, intersect_cache.cross_cache,
                stretch_3d_active=stretch_3d_active, do_classify=needs_classify, do_stretch=needs_stretch,
            ):
                if needs_classify:
                    intersect_cache.sync_classify(props, _obj_cache)
                if needs_stretch:
                    worker_ipc.set_stretch_params_dirty(False)
                    stretch.rebuild(props, _obj_cache, context)
            else:
                if needs_stretch:
                    worker_ipc.set_stretch_params_dirty(False)
                worker_ipc.start_poller(_apply_worker_result, _on_pending_timer)

        if not (props.show_intersect and not props.is_muted):
            intersect_cache.clear_batches()

        if not (props.show_stretch and not props.is_muted):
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
    stretch_3d_active = prop_3d and not prop_3d.is_muted and draw_3d.any_viewport_stretch_active()

    if not uv_active and not stretch_3d_active:
        return

    if bpy.context.mode != 'EDIT_MESH':
        if _obj_cache:
            _obj_cache.clear()
            intersect_cache.clear_mode_exit()
            padding.clear()
            stretch.clear()
        else:
            intersect_cache.clear_mode_exit()

        _cancel_debounce()
        _tag_redraw()
        return

    # Empty cache in edit mode -> just entered edit or enabled an overlay.
    force_rebuild = False
    if not _obj_cache and (uv_active or stretch_3d_active):
        force_rebuild = True

    if not force_rebuild:
        for obj in bpy.context.scene.objects:
            if obj.type == 'MESH' and obj.mode == 'EDIT' and obj.name not in _obj_cache:
                force_rebuild = True
                break

    geometry_changed, _changed_mesh_data_names = utils.collect_depsgraph_mesh_updates(depsgraph, geometry_only=True)

    if geometry_changed and stretch_3d_active:
        stretch.fast_update_3d_positions(bpy.context)

    if geometry_changed:
        # Flag changed meshes as dirty instead of clearing hash immediately,
        # allowing mesh_data.build_obj_data to catch false alarms from depsgraph.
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

    shader = shaders.get_smooth_color()
    if shader is None:
        return

    try:
        gpu.state.blend_set('ALPHA')
        gpu.state.depth_test_set('NONE')
        shader.bind()

        if props.show_stretch:
            stretch.draw(props, bpy.context)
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
            intersect_cache.draw(props, shader)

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
    global draw_handler

    if draw_handler:
        bpy.types.SpaceImageEditor.draw_handler_remove(draw_handler, 'WINDOW')
        draw_handler = None

    if depsgraph_update_handler in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(depsgraph_update_handler)

    _cancel_debounce()
    worker_ipc.cancel_poller()

    offscreen.free()
    padding.clear()
    stretch.clear()

    _obj_cache.clear()
    intersect_cache.clear_all(reset_constants=True)
    utils.log_clear()
