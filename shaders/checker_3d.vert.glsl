void main() {
    v_uv = realUV;
    v_heatColor = heatColor;
    vec4 view_pos = ModelViewMatrix * vec4(pos, 1.0);

    bool is_persp = abs(ProjectionMatrix[3][3]) < 0.001;

    if (is_persp) {
        // Layer 1 (3D stretch): stays behind Layer 2 (3D seams)
        float actual_dist = length(view_pos.xyz);
        float bias = (actual_dist * 0.0006 + 0.0005);
        vec3 view_dir = view_pos.xyz / actual_dist;
        view_pos.xyz -= view_dir * bias;
        gl_Position = ProjectionMatrix * view_pos;
    } else {
        gl_Position = ProjectionMatrix * view_pos;
        gl_Position.z += 0.001 * ProjectionMatrix[2][2];
    }
}
