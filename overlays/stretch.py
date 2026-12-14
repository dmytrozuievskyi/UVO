import math
import bpy
import gpu
import numpy
from gpu_extras.batch import batch_for_shader

from .. import utils
from . import shaders
from . import stretch_math

_ZOOM_THRESHOLDS = [4.0, 8.0, 16.0, 32.0]
_ZOOM_DIVISIONS  = [10, 20, 40, 80, 160]

_geo_batch = None
_heatmap_batch = None
_stretch_3d_cache = {}


def get_zoom(context):
    """Zoom factor relative to 256 logical px/UV unit, derived from projection matrix."""
    try:
        matrix = gpu.matrix.get_projection_matrix()
        pixel_size = utils.get_pixel_size(context)
        pixels_per_uv = (abs(matrix[0][0]) * context.region.width * 0.5) / pixel_size
        return max(0.01, pixels_per_uv / 256.0)
    except Exception:
        return 1.0


def get_zoom_level(context):
    z = get_zoom(context)
    for i, threshold in enumerate(_ZOOM_THRESHOLDS):
        if z < threshold:
            return i + 1
    return 5


def get_divisions(zoom_level):
    return _ZOOM_DIVISIONS[max(0, min(zoom_level - 1, 4))]


def _build_checker_2d_batch(coords, warped_uvs, colors):
    shader = shaders.get_checker_2d()
    if shader is None or not coords:
        return None
    try:
        return batch_for_shader(shader, 'TRIS', {
            "pos": coords,
            "warpedUV": warped_uvs,
            "color": colors,
        })
    except Exception as e:
        utils.log_error("stretch_checker_precomputed", e)
        return None


def _build_heatmap_2d_batch(coords, colors):
    shader = shaders.get_heatmap_2d()
    if shader is None or not coords:
        return None
    try:
        return batch_for_shader(shader, 'TRIS', {
            "pos": coords,
            "color": colors,
        })
    except Exception as e:
        utils.log_error("stretch_heatmap_precomputed", e)
        return None


def _draw_checker_2d(batch, opacity, context, use_tint=False):
    if batch is None:
        return
    shader = shaders.get_checker_2d()
    if shader is None:
        return
    divisions = get_divisions(get_zoom_level(context))
    try:
        shader.bind()
        shader.uniform_float("opacity", opacity)
        shader.uniform_float("divisions", float(divisions))
        shader.uniform_float("aspect_y", 1.0)
        shader.uniform_int("use_tint", 1 if use_tint else 0)
        batch.draw(shader)
    except Exception as e:
        utils.log_error("stretch_checker", e)


def _draw_heatmap_2d(batch, opacity):
    if batch is None:
        return
    shader = shaders.get_heatmap_2d()
    if shader is None:
        return
    try:
        shader.bind()
        shader.uniform_float("opacity", opacity)
        batch.draw(shader)
    except Exception as e:
        utils.log_error("stretch_heatmap", e)


def _draw_checker_3d(stretch_3d_cache, opacity, context, use_tint=False):
    try:
        shader = shaders.get_checker_3d()
        if shader is None:
            return
        shader.bind()
        shader.uniform_float("opacity", opacity)
        shader.uniform_int("use_tint", 1 if use_tint else 0)

        pixel_size = utils.get_pixel_size(context)
        logical_height = max(1.0, float(context.region.height)) / pixel_size

        base_mv = gpu.matrix.get_model_view_matrix()
        base_proj = gpu.matrix.get_projection_matrix()
        shader.uniform_float("ModelViewMatrix", base_mv)
        shader.uniform_float("ProjectionMatrix", base_proj)

        is_persp = abs(base_proj[3][3]) < 0.001
        proj_y = max(abs(base_proj[1][1]), 1e-4)
        if is_persp:
            view_dist = 10.0
            if hasattr(context, 'region_data') and hasattr(context.region_data, 'view_distance'):
                view_dist = max(float(context.region_data.view_distance), 1e-4)
            world_height = (2.0 * view_dist) / proj_y
        else:
            world_height = 2.0 / proj_y

        logical_px_per_meter = logical_height / max(world_height, 1e-6)
        target_cell_px = 40.0

        for obj_name, cache in stretch_3d_cache.items():
            if cache.get('topo_modified'):
                continue
            batch_key = 'batch_checker'
            if cache.get(batch_key) is None:
                if not cache.get('world_coords') or not cache.get('uv_coords') or not cache.get('checker_colors'):
                    continue
                cache[batch_key] = batch_for_shader(
                    shader, 'TRIS',
                    {
                        "pos": cache['world_coords'],
                        "realUV": cache['uv_coords'],
                        "heatColor": cache['checker_colors'],
                    }
                )

            obj = context.scene.objects.get(obj_name)
            if obj:
                res_x = 2048.0
                res_y = 2048.0
                target_texel = 0.0
                if hasattr(obj, 'uv_id_props'):
                    res_x = max(1.0, float(obj.uv_id_props.tex_res_x))
                    res_y = max(1.0, float(obj.uv_id_props.tex_res_y))
                    target_texel = float(obj.uv_id_props.stretch_internal_texel)
                aspect_y = res_y / res_x

                if target_texel > 0.0:
                    uv_per_meter = target_texel / res_x
                else:
                    uv_area = cache.get('total_uv_area', 0.0)
                    surf_area = cache.get('total_surf_area', 0.0)
                    if uv_area > 1e-12 and surf_area > 1e-12:
                        uv_per_meter = math.sqrt((uv_area / surf_area) * aspect_y)
                    else:
                        uv_per_meter = 1.0

                logical_px_per_uv = logical_px_per_meter / max(uv_per_meter, 1e-6)
                raw_divisions = logical_px_per_uv / target_cell_px
                divisions = 2.0 ** math.floor(math.log2(max(raw_divisions, 1.0)))
                divisions = max(1.0, min(divisions, 4096.0))

                shader.uniform_float("divisions", divisions)
                shader.uniform_float("aspect_y", aspect_y)
                cache[batch_key].draw(shader)

    except Exception as e:
        utils.log_error("stretch_3d_checker", e)


def _draw_heatmap_3d(stretch_3d_cache, opacity, context):
    try:
        shader = shaders.get_heatmap_3d()
        if shader is None:
            return
        shader.bind()
        shader.uniform_float("opacity", opacity)

        base_mv = gpu.matrix.get_model_view_matrix()
        base_proj = gpu.matrix.get_projection_matrix()
        shader.uniform_float("ModelViewMatrix", base_mv)
        shader.uniform_float("ProjectionMatrix", base_proj)

        for obj_name, cache in stretch_3d_cache.items():
            if cache.get('topo_modified'):
                continue
            if cache.get('batch') is None:
                if not cache.get('world_coords') or not cache.get('heatmap_colors'):
                    continue
                cache['batch'] = batch_for_shader(
                    shader, 'TRIS',
                    {"pos": cache['world_coords'], "color": cache['heatmap_colors']}
                )

            obj = context.scene.objects.get(obj_name)
            if obj:
                cache['batch'].draw(shader)

    except Exception as e:
        utils.log_error("stretch_3d_heatmap", e)


def rebuild(props, obj_cache, context):
    """Synchronous fallback: compute island stretch and rebuild 2D/3D caches."""
    results = {}
    for obj_name, cache in obj_cache.items():
        islands = cache.get('islands')
        if not islands:
            continue

        tex_w = cache.get('tex_w', 1024.0)
        tex_h = cache.get('tex_h', 1024.0)
        target_texel = cache.get('target_texel', 0.0)

        coords = []
        warped_uvs = []
        checker_colors = []
        heatmap_colors = []
        for isle in islands:
            co, wuv, chk, hm = stretch_math.compute_island_stretch(
                isle, tex_w, tex_h, target_texel
            )
            coords.extend(co)
            warped_uvs.extend(wuv)
            checker_colors.extend(chk)
            heatmap_colors.extend(hm)

        results[obj_name] = {
            'coords': coords,
            'warped_uvs': warped_uvs,
            'checker_colors': checker_colors,
            'heatmap_colors': heatmap_colors,
        }

    rebuild_from_worker_data(results, obj_cache, context)


def clear_stale(active_names):
    global _stretch_3d_cache
    for name in list(_stretch_3d_cache.keys()):
        if name not in active_names:
            del _stretch_3d_cache[name]


def has_valid_3d_batches(active_names):
    if not _stretch_3d_cache:
        return False
    for name in active_names:
        if name not in _stretch_3d_cache:
            return False
        cache = _stretch_3d_cache[name]
        # Check if stretch DATA exists, not the GPU batch.
        # The GPU batch is lazily rebuilt on draw; batch=None is normal
        # during interactive editing after fast_update_3d_positions.
        if not cache.get('heatmap_colors') and not cache.get('checker_colors'):
            return False
    return True


def rebuild_from_worker_data(results, obj_cache, context):
    global _geo_batch, _heatmap_batch

    all_coords  = []
    all_warped  = []
    all_checker = []
    all_heatmap = []

    for data in results.values():
        all_coords.extend(data['coords'])
        all_warped.extend(data['warped_uvs'])
        all_checker.extend(data['checker_colors'])
        all_heatmap.extend(data['heatmap_colors'])

    _geo_batch     = _build_checker_2d_batch(all_coords, all_warped, all_checker)
    _heatmap_batch = _build_heatmap_2d_batch(all_coords, all_heatmap)

    _rebuild_3d_cache(results, obj_cache)


def set_3d_topo_modified(obj_name, topo_modified):
    """Update cached topology-modified flag so 3D stretch hides/restores cleanly."""
    if obj_name in _stretch_3d_cache:
        _stretch_3d_cache[obj_name]['topo_modified'] = topo_modified


def has_topo_modified_3d(obj_names=None) -> bool:
    """Return True if any active 3D stretch object is hidden due to topology-changing modifiers."""
    if obj_names is None:
        return any(c.get('topo_modified', False) for c in _stretch_3d_cache.values())
    return any(
        _stretch_3d_cache.get(name, {}).get('topo_modified', False)
        for name in obj_names
    )


def _rebuild_3d_cache(results, obj_cache):
    """Build per-object 3D overlay data, filtering hidden faces."""
    global _stretch_3d_cache

    for name in list(_stretch_3d_cache.keys()):
        if name not in obj_cache:
            del _stretch_3d_cache[name]

    for obj_name, data in results.items():
        if obj_name not in obj_cache:
            continue
        cache = obj_cache[obj_name]
        islands = cache.get('islands')
        if not islands:
            continue

        world_coords = []
        uv_coords = []
        vert_indices = []
        heatmap_colors = []
        checker_colors = []
        total_uv_area = 0.0
        total_surf_area = 0.0

        tri_offset = 0
        for isle in islands:
            total_uv_area += getattr(isle, 'uv_area', 0.0)
            total_surf_area += getattr(isle, 'surface_area', 0.0)
            hide_flags = getattr(isle, 'hide_flags', None)
            for i in range(len(isle.tris)):
                idx_start = (tri_offset + i) * 3
                idx_end   = idx_start + 3

                if hide_flags and hide_flags[i]:
                    continue

                if hasattr(isle, 'world_tris') and isle.world_tris:
                    world_coords.extend(isle.world_tris[i])
                if hasattr(isle, 'vert_indices') and isle.vert_indices:
                    vert_indices.extend(isle.vert_indices[i])
                uv_coords.extend(isle.tris[i])

                heatmap_colors.extend(data['heatmap_colors'][idx_start:idx_end])
                checker_colors.extend(data['checker_colors'][idx_start:idx_end])

            tri_offset += len(isle.tris)

        _stretch_3d_cache[obj_name] = {
            'world_coords': world_coords,
            'uv_coords': uv_coords,
            'vert_indices': vert_indices,
            'vert_count': cache.get('vert_count'),
            'face_count': cache.get('face_count'),
            'topo_modified': cache.get('topo_modified', False),
            'heatmap_colors': heatmap_colors,
            'checker_colors': checker_colors,
            'total_uv_area': total_uv_area,
            'total_surf_area': total_surf_area,
            'batch': None,
            'batch_checker': None,
        }


def fast_update_3d_positions(context):
    """Instantly update 3D overlay vertices during drag by reading eval_mesh."""
    if not _stretch_3d_cache:
        return

    depsgraph = context.evaluated_depsgraph_get()
    for obj_name, cache in _stretch_3d_cache.items():
        if cache.get('topo_modified'):
            continue
        if not cache.get('vert_indices') or not cache.get('world_coords'):
            continue

        obj = bpy.data.objects.get(obj_name)
        if not obj:
            continue

        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.data
        vert_count = cache.get('vert_count')

        if vert_count is None:
            if not mesh.vertices:
                continue
            verts = numpy.empty((len(mesh.vertices), 3), dtype=numpy.float32)
            mesh.vertices.foreach_get('co', verts.ravel())
        else:
            verts, topo_changed = utils.get_eval_verts_if_matching(
                obj, vert_count, cache.get('face_count'), depsgraph=depsgraph
            )
            if topo_changed:
                cache['topo_modified'] = True
                continue
            if verts is None:
                continue

        try:
            indices = numpy.array(cache['vert_indices'], dtype=numpy.int32)
            if numpy.max(indices) >= len(verts):
                continue

            flat_indices = indices.ravel()
            new_coords = verts[flat_indices]

            mat = numpy.array(eval_obj.matrix_world, dtype=numpy.float32)
            ones = numpy.ones((new_coords.shape[0], 1), dtype=numpy.float32)
            new_coords_4d = numpy.hstack([new_coords, ones])
            world_coords_4d = numpy.dot(new_coords_4d, mat.T)
            cache['world_coords'] = world_coords_4d[:, :3].tolist()

            cache['batch'] = None
            cache['batch_checker'] = None
        except Exception:
            pass


def draw(props, context):
    """Draw 2D stretch overlay layers."""
    mode    = props.stretch_mode
    opacity = props.stretch_opacity

    if mode == 'HEATMAP':
        _draw_heatmap_2d(_heatmap_batch, opacity)
    elif mode == 'CHECKER':
        _draw_checker_2d(_geo_batch, opacity, context, use_tint=False)
    elif mode == 'BOTH':
        _draw_checker_2d(_geo_batch, opacity, context, use_tint=True)


def draw_3d(props_3d, context):
    """Draw 3D stretch overlay layers."""
    if not _stretch_3d_cache:
        return

    mode = props_3d.stretch_3d_mode
    opacity = props_3d.stretch_3d_opacity

    if mode == 'HEATMAP':
        _draw_heatmap_3d(_stretch_3d_cache, opacity, context)
    elif mode == 'CHECKER':
        _draw_checker_3d(_stretch_3d_cache, opacity, context, use_tint=False)
    elif mode == 'BOTH':
        _draw_checker_3d(_stretch_3d_cache, opacity, context, use_tint=True)


def clear_2d():
    global _geo_batch, _heatmap_batch
    _geo_batch = None
    _heatmap_batch = None


def clear_3d():
    global _stretch_3d_cache
    _stretch_3d_cache.clear()


def clear():
    """Release GPU batches and caches. Called on unregister."""
    clear_2d()
    clear_3d()
