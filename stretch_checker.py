from . import utils
import gpu
from gpu_extras.batch import batch_for_shader
from . import stretch

_ZOOM_THRESHOLDS = [4.0, 8.0, 16.0, 32.0]
_ZOOM_DIVISIONS  = [10, 20, 40, 80, 160]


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


_VERT_SRC = """
void main() {
    uvCoord = warpedUV;
    heatColor = color;
    gl_Position = ModelViewProjectionMatrix * vec4(pos, 1.0);
}
"""

# Per-fragment checker. mod() avoids negative-modulo issues outside 0-1 tile.
_FRAG_SRC = stretch.build_checker_frag_src("uvCoord * float(divisions)", "heatColor")

_shader = None

def _get_shader():
    global _shader
    if _shader is not None:
        return _shader

    try:
        vert_out = gpu.types.GPUStageInterfaceInfo("stretch_checker_iface")
        vert_out.smooth('VEC2', "uvCoord")
        vert_out.smooth('VEC4', "heatColor")

        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('MAT4',  "ModelViewProjectionMatrix")
        info.push_constant('FLOAT', "opacity")
        info.push_constant('INT',   "divisions")
        info.push_constant('INT',   "use_tint")
        info.vertex_in(0, 'VEC3', "pos")
        info.vertex_in(1, 'VEC2', "warpedUV")
        info.vertex_in(2, 'VEC4', "color")
        info.vertex_out(vert_out)
        info.fragment_out(0, 'VEC4', "fragColor")
        info.vertex_source(_VERT_SRC)
        info.fragment_source(_FRAG_SRC)

        _shader = gpu.shader.create_from_info(info)

    except Exception as e:
        utils.log_error("stretch_checker_shader", e)
        _shader = None

    return _shader


def draw(batch, opacity, context, use_tint=False):
    """Draw the checker grid."""
    if batch is None:
        return

    shader = _get_shader()
    if shader is None:
        return

    zoom_level = get_zoom_level(context)
    divisions  = get_divisions(zoom_level)

    try:
        shader.bind()
        shader.uniform_float("opacity",    opacity)
        shader.uniform_int(  "divisions",  divisions)
        shader.uniform_int(  "use_tint",   1 if use_tint else 0)
        batch.draw(shader)
    except Exception as e:
        utils.log_error("stretch_checker", e)


def build_batch_from_precomputed(coords, warped_uvs, colors):
    """Build GPU batch from pre-computed worker data (no math, just batch_for_shader)."""
    shader = _get_shader()
    if shader is None:
        return None
    if not coords:
        return False
    try:
        return batch_for_shader(shader, 'TRIS', {
            "pos": coords,
            "warpedUV": warped_uvs,
            "color": colors,
        })
    except Exception as e:
        utils.log_error("stretch_checker_precomputed", e)
        return None


def clear():
    """Release the cached shader on unregister."""
    global _shader
    _shader = None
