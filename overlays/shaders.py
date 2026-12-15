from pathlib import Path
import gpu
from .. import utils

_SHADER_DIR = Path(__file__).resolve().parent.parent / "shaders"
_cache = {}


def _load_glsl(filename: str) -> str:
    return (_SHADER_DIR / filename).read_text(encoding='utf-8')


def _get_or_create(key: str, builder):
    shader = _cache.get(key)
    if shader is not None:
        return shader
    try:
        shader = builder()
        _cache[key] = shader
    except Exception as e:
        utils.log_error(f"shader_{key}", e)
        shader = None
    return shader


def get_smooth_color():
    """Return cached built-in SMOOTH_COLOR shader."""
    return _get_or_create('smooth_color', lambda: gpu.shader.from_builtin('SMOOTH_COLOR'))


def get_polyline_smooth_color():
    """Return cached built-in POLYLINE_SMOOTH_COLOR shader."""
    return _get_or_create('polyline_smooth_color', lambda: gpu.shader.from_builtin('POLYLINE_SMOOTH_COLOR'))


def bind_polyline(context, line_width_logical, scale_dpi=True):
    """Bind DPI-aware POLYLINE_SMOOTH_COLOR shader (with SMOOTH_COLOR fallback)."""
    poly = get_polyline_smooth_color()
    if poly is not None:
        scale = utils.get_pixel_size(context) if scale_dpi else 1.0
        region = getattr(context, 'region', None) if context else None
        if region is not None:
            vp = (float(region.width), float(region.height))
        else:
            vp_raw = gpu.state.viewport_get()
            vp = (float(vp_raw[2]), float(vp_raw[3]))
        poly.bind()
        poly.uniform_float("viewportSize", vp)
        poly.uniform_float("lineWidth", float(line_width_logical) * scale)
        return poly

    sh = get_smooth_color()
    if sh is not None:
        gpu.state.line_width_set(float(line_width_logical))
        sh.bind()
    return sh


def get_checker_2d():
    """Return compiled 2D stretch checker shader."""
    def _build():
        vert_out = gpu.types.GPUStageInterfaceInfo("stretch_checker_2d_iface")
        vert_out.smooth('VEC2', "v_uv")
        vert_out.smooth('VEC4', "v_heatColor")

        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('MAT4',  "ModelViewProjectionMatrix")
        info.push_constant('FLOAT', "opacity")
        info.push_constant('FLOAT', "divisions")
        info.push_constant('FLOAT', "aspect_y")
        info.push_constant('INT',   "use_tint")
        info.vertex_in(0, 'VEC3', "pos")
        info.vertex_in(1, 'VEC2', "warpedUV")
        info.vertex_in(2, 'VEC4', "color")
        info.vertex_out(vert_out)
        info.fragment_out(0, 'VEC4', "fragColor")
        info.vertex_source(_load_glsl("checker_2d.vert.glsl"))
        info.fragment_source(_load_glsl("checker.frag.glsl"))
        return gpu.shader.create_from_info(info)

    return _get_or_create('checker_2d', _build)


def get_checker_3d():
    """Return compiled 3D stretch checker shader."""
    def _build():
        vert_out = gpu.types.GPUStageInterfaceInfo("stretch_checker_3d_iface")
        vert_out.smooth('VEC2', "v_uv")
        vert_out.smooth('VEC4', "v_heatColor")

        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('MAT4',  "ModelViewMatrix")
        info.push_constant('MAT4',  "ProjectionMatrix")
        info.push_constant('FLOAT', "opacity")
        info.push_constant('FLOAT', "divisions")
        info.push_constant('FLOAT', "aspect_y")
        info.push_constant('INT',   "use_tint")
        info.vertex_in(0, 'VEC3', "pos")
        info.vertex_in(1, 'VEC2', "realUV")
        info.vertex_in(2, 'VEC4', "heatColor")
        info.vertex_out(vert_out)
        info.fragment_out(0, 'VEC4', "fragColor")
        info.vertex_source(_load_glsl("checker_3d.vert.glsl"))
        info.fragment_source(_load_glsl("checker.frag.glsl"))
        return gpu.shader.create_from_info(info)

    return _get_or_create('checker_3d', _build)


def get_heatmap_2d():
    """Return compiled 2D stretch heatmap shader."""
    def _build():
        vert_out = gpu.types.GPUStageInterfaceInfo("stretch_heatmap_2d_iface")
        vert_out.smooth('VEC4', "v_color")

        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('MAT4',  "ModelViewProjectionMatrix")
        info.push_constant('FLOAT', "opacity")
        info.vertex_in(0, 'VEC3', "pos")
        info.vertex_in(1, 'VEC4', "color")
        info.vertex_out(vert_out)
        info.fragment_out(0, 'VEC4', "fragColor")
        info.vertex_source(_load_glsl("heatmap_2d.vert.glsl"))
        info.fragment_source(_load_glsl("heatmap.frag.glsl"))
        return gpu.shader.create_from_info(info)

    return _get_or_create('heatmap_2d', _build)


def get_heatmap_3d():
    """Return compiled 3D stretch heatmap shader."""
    def _build():
        vert_out = gpu.types.GPUStageInterfaceInfo("stretch_heatmap_3d_iface")
        vert_out.smooth('VEC4', "v_color")

        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('MAT4',  "ModelViewMatrix")
        info.push_constant('MAT4',  "ProjectionMatrix")
        info.push_constant('FLOAT', "opacity")
        info.vertex_in(0, 'VEC3', "pos")
        info.vertex_in(1, 'VEC4', "color")
        info.vertex_out(vert_out)
        info.fragment_out(0, 'VEC4', "fragColor")
        info.vertex_source(_load_glsl("heatmap_3d.vert.glsl"))
        info.fragment_source(_load_glsl("heatmap.frag.glsl"))
        return gpu.shader.create_from_info(info)

    return _get_or_create('heatmap_3d', _build)


def get_composite():
    """Return compiled offscreen additive-threshold composite shader."""
    def _build():
        iface = gpu.types.GPUStageInterfaceInfo("uvo_iface")
        iface.smooth('VEC2', "uvInterp")

        info = gpu.types.GPUShaderCreateInfo()
        info.vertex_in(0, 'VEC2', "pos")
        info.vertex_in(1, 'VEC2', "uv")
        info.vertex_out(iface)
        info.fragment_out(0, 'VEC4', "fragColor")
        info.sampler(0, 'FLOAT_2D', "image")
        info.push_constant('FLOAT', "opacity")
        info.push_constant('FLOAT', "threshold")
        info.vertex_source(_load_glsl("composite.vert.glsl"))
        info.fragment_source(_load_glsl("composite.frag.glsl"))
        return gpu.shader.create_from_info(info)

    return _get_or_create('composite', _build)


def get_seam_3d():
    """Return compiled depth-biased 3D UV seam shader."""
    def _build():
        iface = gpu.types.GPUStageInterfaceInfo("seam_3d_iface")
        iface.smooth('FLOAT', "v_side_px")

        info = gpu.types.GPUShaderCreateInfo()
        info.vertex_in(0, 'VEC3', "pos_a")
        info.vertex_in(1, 'VEC3', "pos_b")
        info.vertex_in(2, 'VEC2', "corner")
        info.vertex_out(iface)
        info.fragment_out(0, 'VEC4', "fragColor")
        info.push_constant('MAT4',  "ModelViewMatrix")
        info.push_constant('MAT4',  "ProjectionMatrix")
        info.push_constant('VEC4',  "outer_color")
        info.push_constant('VEC4',  "inner_color")
        info.push_constant('VEC2',  "viewport_size")
        info.push_constant('FLOAT', "outer_width")
        info.push_constant('FLOAT', "inner_width")
        info.push_constant('FLOAT', "depth_bias_multiplier")
        info.vertex_source(_load_glsl("seam_3d.vert.glsl"))
        info.fragment_source(_load_glsl("seam_3d.frag.glsl"))
        return gpu.shader.create_from_info(info)

    return _get_or_create('seam_3d', _build)


def clear():
    """Release all compiled shader references on unregister."""
    _cache.clear()
