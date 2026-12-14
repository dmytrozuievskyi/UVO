void main() {
    vec4 va = ModelViewMatrix * vec4(pos_a, 1.0);
    vec4 vb = ModelViewMatrix * vec4(pos_b, 1.0);

    bool is_persp = abs(ProjectionMatrix[3][3]) < 0.001;

    if (is_persp) {
        // Layer 2 (3D seams): biased in front of mesh and Layer 1 (3D stretch)
        float z_near = -1e-4;
        if (va.z > z_near && vb.z > z_near) {
            v_side_px = 0.0;
            gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
            return;
        }
        if (va.z > z_near) {
            float t = (z_near - va.z) / (vb.z - va.z);
            va = mix(va, vb, t);
        } else if (vb.z > z_near) {
            float t = (z_near - vb.z) / (va.z - vb.z);
            vb = mix(vb, va, t);
        }

        float da = max(length(va.xyz), 1e-5);
        va.xyz -= (va.xyz / da) * (da * 0.001 + 0.0008) * depth_bias_multiplier;
        float db = max(length(vb.xyz), 1e-5);
        vb.xyz -= (vb.xyz / db) * (db * 0.001 + 0.0008) * depth_bias_multiplier;
    }

    vec4 ca = ProjectionMatrix * va;
    vec4 cb = ProjectionMatrix * vb;

    if (!is_persp) {
        float z_bias = (0.002 * depth_bias_multiplier) * ProjectionMatrix[2][2];
        ca.z += z_bias;
        cb.z += z_bias;
    }

    vec2 ndc_a = ca.xy / ca.w;
    vec2 ndc_b = cb.xy / cb.w;
    vec2 half_vp = viewport_size * 0.5;
    vec2 screen_a = ndc_a * half_vp;
    vec2 screen_b = ndc_b * half_vp;
    vec2 dir = screen_b - screen_a;
    float seg_len = length(dir);
    vec2 nrm = (seg_len > 1e-4) ? vec2(-dir.y, dir.x) / seg_len : vec2(0.0, 1.0);

    float half_quad = (outer_width + 1.0) * 0.5;
    v_side_px = corner.y * half_quad;

    vec4 clip_pos = (corner.x < 0.5) ? ca : cb;
    vec2 offset_px = nrm * v_side_px;
    clip_pos.xy += (offset_px / half_vp) * clip_pos.w;
    gl_Position = clip_pos;
}
