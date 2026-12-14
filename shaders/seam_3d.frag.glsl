void main() {
    float d = abs(v_side_px);
    float half_outer = outer_width * 0.5;
    float outer_alpha = 1.0 - smoothstep(half_outer - 0.5, half_outer + 0.5, d);
    if (outer_alpha <= 0.001) {
        discard;
    }

    vec4 col = outer_color;
    if (inner_width > 0.0) {
        float half_inner = inner_width * 0.5;
        float inner_mix = 1.0 - smoothstep(half_inner - 0.5, half_inner + 0.5, d);
        col = mix(outer_color, inner_color, inner_mix);
    }
    fragColor = vec4(col.rgb, col.a * outer_alpha);
}
