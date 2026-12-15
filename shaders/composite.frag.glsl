void main() {
    vec4 val = texture(image, uvInterp);
    if (val.g >= threshold || val.b >= threshold) {
        fragColor = vec4(0.15, 0.50, 1.0, opacity);
    } else if (val.r >= threshold) {
        fragColor = vec4(1.0, 0.0, 0.0, opacity);
    } else {
        discard;
    }
}
