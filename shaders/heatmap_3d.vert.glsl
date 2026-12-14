void main() {
    v_color = color;
    vec4 view_pos = ModelViewMatrix * vec4(pos, 1.0);
    if (abs(ProjectionMatrix[3][3]) < 0.001) {
        // Layer 1 (3D stretch): stays behind Layer 2 (3D seams)
        float dist = length(view_pos.xyz);
        float bias = (dist * 0.0006 + 0.0005);
        vec3 view_dir = view_pos.xyz / dist;
        view_pos.xyz -= view_dir * bias;
        gl_Position = ProjectionMatrix * view_pos;
    } else {
        // Orthographic (Layer 1 behind 3D seams)
        gl_Position = ProjectionMatrix * view_pos;
        gl_Position.z += 0.001 * ProjectionMatrix[2][2];
    }
}
