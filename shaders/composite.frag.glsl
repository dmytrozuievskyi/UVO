void main() {
    float val = texture(image, uvInterp).r;
    if (val < threshold) discard;
    fragColor = vec4(1.0, 0.0, 0.0, opacity);
}
